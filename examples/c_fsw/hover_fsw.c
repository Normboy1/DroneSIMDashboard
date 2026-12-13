/*
 * Minimal C flight software for flightsim (protocol v1, NDJSON over stdio).
 *
 * Shows how a compiled autopilot plugs into the simulator: read one JSON
 * line per tick from stdin, write one JSON line to stdout, print debug
 * output to stderr (captured and time-stamped by the simulator).
 *
 * Features: complementary attitude filter, baro/accel altitude filter,
 * GNSS position+velocity hold, arm / takeoff / land / disarm.
 * Deliberately dependency-free: the tiny JSON field extractor below is
 * enough for the protocol's flat structures; real projects would link a
 * JSON library (cJSON, jsmn, nlohmann/json, serde_json, ...).
 *
 * Build:  cc -O2 -std=c99 -o hover_fsw hover_fsw.c -lm
 * Run:    flightsim run examples/c_fsw/c_hover.toml --fsw cmd:examples/c_fsw/hover_fsw
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define G 9.80665
#define LINE_MAX_LEN (1 << 16)

/* ------------------------------------------------------------------ JSON helpers */

/* Copy the object/array value of "key" (searching from s) into out. Returns 1 on success. */
static int json_sub(const char *s, const char *key, char *out, size_t cap) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(s, pat);
    if (!p) return 0;
    p += strlen(pat);
    char open = *p, close = open == '{' ? '}' : open == '[' ? ']' : 0;
    if (!close) return 0;
    int depth = 0;
    size_t n = 0;
    for (; *p && n + 1 < cap; p++) {
        out[n++] = *p;
        if (*p == open) depth++;
        else if (*p == close && --depth == 0) break;
    }
    out[n] = 0;
    return 1;
}

static int json_num(const char *s, const char *key, double *v) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(s, pat);
    if (!p) return 0;
    p += strlen(pat);
    if (*p == 'n') return 0; /* null */
    *v = strtod(p, NULL);
    return 1;
}

static int json_vec3(const char *s, const char *key, double v[3]) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":[", key);
    const char *p = strstr(s, pat);
    if (!p) return 0;
    char *end;
    p += strlen(pat);
    for (int i = 0; i < 3; i++) {
        v[i] = strtod(p, &end);
        p = end + 1;
    }
    return 1;
}

/* ------------------------------------------------------------------ state */

typedef enum { DISARMED, IDLE, FLYING, LANDING } mode_t_;
static const char *MODE_NAMES[] = {"DISARMED", "IDLE", "FLYING", "LANDING"};

static struct {
    double mass, tmax, arm_d, cq, J[3];
    double home_lat, home_lon, home_alt, dt;
    /* estimates */
    double roll, pitch, yaw, alt, vz_up, baro_ref;
    int att_init, baro_init;
    double gps_n, gps_e, gps_vn, gps_ve;
    int gps_valid;
    /* control */
    mode_t_ mode;
    double alt_sp, yaw_sp, hold_n, hold_e, vz_int, land_timer, voltage;
    double rp_int[2];
    double gyro[3];
} S;

static double clampd(double x, double lo, double hi) { return x < lo ? lo : x > hi ? hi : x; }
static double wrap(double a) { return fmod(a + 3 * M_PI, 2 * M_PI) - M_PI; }

static void handle_init(const char *line) {
    char veh[4096], home[512];
    memset(&S, 0, sizeof S);
    json_sub(line, "vehicle", veh, sizeof veh);
    json_num(veh, "mass", &S.mass);
    json_num(veh, "max_thrust_per_motor", &S.tmax);
    double arm;
    json_num(veh, "arm_length", &arm);
    S.arm_d = arm / sqrt(2.0);
    json_num(veh, "torque_coeff", &S.cq);
    json_num(veh, "ixx", &S.J[0]);
    json_num(veh, "iyy", &S.J[1]);
    json_num(veh, "izz", &S.J[2]);
    json_sub(line, "home", home, sizeof home);
    json_num(home, "lat", &S.home_lat);
    json_num(home, "lon", &S.home_lon);
    json_num(home, "alt", &S.home_alt);
    double rate = 250;
    json_num(line, "controller_rate", &rate);
    S.dt = 1.0 / rate;
    S.voltage = 16.8;
    fprintf(stderr, "c-hover-fsw: init mass=%.2f kg tmax=%.1f N rate=%.0f Hz\n", S.mass, S.tmax, rate);
    printf("{\"type\":\"ready\",\"name\":\"c-hover-fsw\",\"version\":\"0.3.0\"}\n");
    fflush(stdout);
}

static void estimate(const char *line, char *ev) {
    char buf[1024];
    double gyro[3] = {0}, acc[3] = {0};
    if (json_sub(line, "imu", buf, sizeof buf)) {
        json_vec3(buf, "gyro", gyro);
        json_vec3(buf, "accel", acc);
        memcpy(S.gyro, gyro, sizeof gyro);
        double r_acc = atan2(-acc[1], -acc[2]);
        double p_acc = atan2(acc[0], sqrt(acc[1] * acc[1] + acc[2] * acc[2]));
        if (!S.att_init) {
            S.roll = r_acc, S.pitch = p_acc, S.att_init = 1;
        }
        /* Euler rate kinematics (small-angle cross terms included) */
        double cr = cos(S.roll), sr = sin(S.roll), tp = tan(S.pitch), cp = cos(S.pitch);
        double rd = gyro[0] + (gyro[1] * sr + gyro[2] * cr) * tp;
        double pd = gyro[1] * cr - gyro[2] * sr;
        double yd = (gyro[1] * sr + gyro[2] * cr) / cp;
        double k = S.mode == FLYING || S.mode == LANDING ? 0.002 : 0.02;
        S.roll = (1 - k) * (S.roll + rd * S.dt) + k * r_acc;
        S.pitch = (1 - k) * (S.pitch + pd * S.dt) + k * p_acc;
        S.yaw = wrap(S.yaw + yd * S.dt);
        /* vertical acceleration (up positive) for the altitude filter */
        double ad = -sin(S.pitch) * acc[0] + sin(S.roll) * cp * acc[1] + cos(S.roll) * cp * acc[2] + G;
        double a_up = S.mode == FLYING || S.mode == LANDING ? -ad : 0.0;
        S.vz_up += a_up * S.dt;
        S.alt += S.vz_up * S.dt;
    }
    if (json_sub(line, "mag", buf, sizeof buf)) {
        double m[3];
        json_vec3(buf, "field", m);
        double cr = cos(S.roll), sr = sin(S.roll), cp = cos(S.pitch), sp = sin(S.pitch);
        double mx = m[0] * cp + m[1] * sr * sp + m[2] * cr * sp;
        double my = m[1] * cr - m[2] * sr;
        double heading = atan2(-my, mx);
        S.yaw = wrap(S.yaw + 0.01 * wrap(heading - S.yaw));
    }
    if (json_sub(line, "baro", buf, sizeof buf)) {
        double a;
        json_num(buf, "alt", &a);
        if (!S.baro_init) S.baro_ref = a, S.baro_init = 1;
        double e = (a - S.baro_ref) - S.alt;
        S.alt += 0.08 * e;
        S.vz_up += 0.04 * e;
    }
    if (json_sub(line, "gps", buf, sizeof buf)) {
        double fix = 0, lat, lon, v[3];
        json_num(buf, "fix", &fix);
        if (fix >= 3 && json_num(buf, "lat", &lat) && json_num(buf, "lon", &lon) && json_vec3(buf, "vel", v)) {
            S.gps_n = (lat - S.home_lat) * M_PI / 180.0 * 6378137.0;
            S.gps_e = (lon - S.home_lon) * M_PI / 180.0 * 6378137.0 * cos(S.home_lat * M_PI / 180.0);
            S.gps_vn = v[0], S.gps_ve = v[1];
            if (!S.gps_valid) strcat(ev, "\"gps_ok\",");
            S.gps_valid = 1;
        } else if (S.gps_valid) {
            S.gps_valid = 0;
            strcat(ev, "\"gps_lost\",");
            fprintf(stderr, "c-hover-fsw: GNSS fix lost, holding attitude level\n");
        }
    }
    if (json_sub(line, "battery", buf, sizeof buf)) json_num(buf, "voltage", &S.voltage);
}

static void commands(const char *line, char *ev) {
    char cmds[4096];
    if (!json_sub(line, "commands", cmds, sizeof cmds) || strlen(cmds) < 3) return;
    if (strstr(cmds, "\"cmd\":\"arm\"") && S.mode == DISARMED) {
        S.mode = IDLE;
        S.yaw_sp = S.yaw;
        S.hold_n = S.gps_n, S.hold_e = S.gps_e;
        strcat(ev, "\"armed\",");
    }
    if (strstr(cmds, "\"cmd\":\"takeoff\"") && S.mode == IDLE) {
        double alt = 5;
        json_num(strstr(cmds, "\"cmd\":\"takeoff\""), "alt", &alt);
        S.alt_sp = alt;
        S.mode = FLYING;
        fprintf(stderr, "c-hover-fsw: takeoff to %.1f m\n", alt);
    }
    if (strstr(cmds, "\"cmd\":\"land\"") && S.mode == FLYING) {
        S.mode = LANDING;
        S.land_timer = 0;
    }
    if (strstr(cmds, "\"cmd\":\"disarm\"") && S.mode != FLYING) S.mode = DISARMED;
}

static void control(double motors[4], char *ev) {
    for (int i = 0; i < 4; i++) motors[i] = 0;
    if (S.mode == DISARMED) return;
    if (S.mode == IDLE) {
        for (int i = 0; i < 4; i++) motors[i] = 0.08;
        S.vz_int = 0;
        return;
    }
    double dt = S.dt;
    /* altitude */
    double vz_sp = S.mode == LANDING ? -0.7 : clampd(1.0 * (S.alt_sp - S.alt), -1.5, 2.0);
    double e = vz_sp - S.vz_up;
    S.vz_int = clampd(S.vz_int + 1.5 * e * dt, -4, 4);
    double a_up = clampd(3.5 * e + S.vz_int, -5, 5);
    double thrust = S.mass * (G + a_up) / (cos(S.roll) * cos(S.pitch));
    /* horizontal: position + velocity hold in world, rotated into heading frame */
    double an = 0, ae = 0;
    if (S.gps_valid) {
        double vn_sp = clampd(0.8 * (S.hold_n - S.gps_n), -3, 3), ve_sp = clampd(0.8 * (S.hold_e - S.gps_e), -3, 3);
        S.rp_int[0] = clampd(S.rp_int[0] + 0.3 * (vn_sp - S.gps_vn) * dt, -2, 2);
        S.rp_int[1] = clampd(S.rp_int[1] + 0.3 * (ve_sp - S.gps_ve) * dt, -2, 2);
        an = 1.6 * (vn_sp - S.gps_vn) + S.rp_int[0];
        ae = 1.6 * (ve_sp - S.gps_ve) + S.rp_int[1];
    }
    double cy = cos(S.yaw), sy = sin(S.yaw);
    double ax = cy * an + sy * ae, ay = -sy * an + cy * ae;
    double lim = 0.4;
    double pitch_sp = clampd(-ax / G, -lim, lim), roll_sp = clampd(ay / G, -lim, lim);
    /* attitude -> rate -> torque */
    double rate_sp[3] = {6.0 * (roll_sp - S.roll), 6.0 * (pitch_sp - S.pitch), 2.5 * wrap(S.yaw_sp - S.yaw)};
    double tau[3], kp[3] = {16, 16, 8};
    for (int i = 0; i < 3; i++) tau[i] = S.J[i] * kp[i] * (rate_sp[i] - S.gyro[i]);
    /* mixer: quad-X, FR ccw, RL ccw, FL cw, RR cw */
    static const int sx[4] = {-1, 1, 1, -1}, sy_[4] = {1, -1, 1, -1}, sz[4] = {1, 1, -1, -1};
    double vr = S.voltage / 16.8;
    double tmax = S.tmax * vr * vr;
    for (int i = 0; i < 4; i++) {
        double t = thrust / 4 + (sx[i] * tau[0] + sy_[i] * tau[1]) / (4 * S.arm_d) + sz[i] * tau[2] / (4 * S.cq);
        t = clampd(t, tmax * 0.0064, tmax);
        motors[i] = sqrt(t / tmax);
    }
    /* land detector */
    if (S.mode == LANDING) {
        if (fabs(S.vz_up) < 0.3 && thrust < 0.75 * S.mass * G) S.land_timer += dt;
        else S.land_timer = 0;
        if (S.land_timer > 1.0) {
            S.mode = DISARMED;
            strcat(ev, "\"landed\",");
            fprintf(stderr, "c-hover-fsw: landed, disarming\n");
        }
    }
}

int main(void) {
    static char line[LINE_MAX_LEN];
    while (fgets(line, sizeof line, stdin)) {
        if (strstr(line, "\"type\":\"init\"")) {
            handle_init(line);
            continue;
        }
        if (strstr(line, "\"type\":\"shutdown\"")) break;
        char ev[512] = "";
        estimate(line, ev);
        commands(line, ev);
        double m[4];
        control(m, ev);
        size_t n = strlen(ev);
        if (n) ev[n - 1] = 0; /* drop trailing comma */
        printf("{\"type\":\"actuators\",\"motors\":[%.5f,%.5f,%.5f,%.5f],\"mode\":\"%s\",\"events\":[%s],"
               "\"log\":{\"est_alt\":%.4f,\"sp_alt\":%.4f,\"est_roll\":%.4f,\"est_pitch\":%.4f,\"est_yaw\":%.4f,"
               "\"est_n\":%.4f,\"est_e\":%.4f,\"sp_n\":%.4f,\"sp_e\":%.4f}}\n",
               m[0], m[1], m[2], m[3], MODE_NAMES[S.mode], ev, S.alt, S.alt_sp, S.roll * 57.2958,
               S.pitch * 57.2958, S.yaw * 57.2958, S.gps_n, S.gps_e, S.hold_n, S.hold_e);
        fflush(stdout);
    }
    return 0;
}
