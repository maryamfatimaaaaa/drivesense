# 02 · Data and features

## 2.1 The real dataset: V-SenseDrive PK
Naveed, Perwaiz, Sultana, Ahmad, Fraz, arXiv:2509.18187 (NUST). Smartphone IMU and GPS (iPhone X, Phyphox) plus 1080p road-facing video (Samsung A16, 30 fps, > 85 GB). Islamabad secondary roads (Sirsyed Chowk ↔ Koral Chowk, ~13 km) and highway (Koral Chowk ↔ Faisal Mosque, ~34 km). 4 drivers / 4 vehicles: Mehran 2003, Wagon R 2017, Corolla 2012, City 2019. The paper defines rule-based sub-behaviour labels (its Table 5) that map to Normal / Aggressive / Risky. arXiv v1 Table 7 reports XGBoost macro-F1 0.892 on a trip-grouped split. Our proposal quotes 0.78 (rule) / 0.39 (session) under leave-one-driver-out. **Check which paper version and protocol these come from before citing them in the final report.**

Hosting: Google Drive (link in the paper). Not reachable from the build sandbox, hence the surrogate.

## 2.2 Surrogate dataset (`drivesense/synth.py`), used for every reported number
Goal: make every stage runnable and testable with the **same schema, scale and label rules**, and with the difficulty structure the proposal expects.

| Property | Real dataset | Surrogate |
|---|---|---|
| trips / drivers / hours | 47 / 4 / 11.0 h | 47 / 4 / 10.99 h (394,002 rows at 10 Hz) |
| road types | secondary, highway | secondary 55 %, highway 45 % of trips |
| IMU / GPS | ~10 Hz effective / 1 Hz, occasional gaps | 10 Hz / 1 Hz, ~0.5 % rows dropped in bursts |
| session labels | instructed behaviour per trip | normal 47 %, aggressive 32 %, risky 21 % of trips |
| traffic | from video | 1 fps counts table (the same table Stage 2 caches) |

Generator mechanics:
1. **Traffic density** λ(t) ∈ [0, 1]: Ornstein–Uhlenbeck process, mean 0.6 (secondary) / 0.3 (highway). Per-frame counts are Poisson. Motorcycles: 1 + 6λ on secondary roads, 0.4 + 2λ on highways. Cars: 1 + 5λ. Trucks are more common on highways.
2. **Partial expression of instructed behaviour.** The driver's actual mode (calm / aggressive / risky) is a Markov chain with ~30 s dwell time. An "aggressive" trip is only 45 % aggressive in practice, a "risky" trip 43 % risky, and a "normal" trip 90 % calm. This is what makes session labels weak (~0.4 F1), matching the paper's finding.
3. **Speed**: a first-order controller toward target = base(road) × (1 − 0.55λ) + driver bias + mode boost (+16 km/h aggressive). Risky mode adds a 7 km/h speed oscillation (8–14 s period).
4. **Events**: Poisson per second. Hard braking happens at base 0.004/s + **0.022·λ (traffic-induced, even when calm)** + 0.035 (aggressive) / 0.025 (risky). Swerves: 0.006 + 0.03·λ on secondary roads (weaving around motorcycles) + mode terms. Event magnitudes are larger in aggressive and risky modes. This builds in the "Pakistani context" effect that the traffic features are meant to explain.
5. **Signals**: a_x = dv/dt + road vibration noise (σ 0.75 secondary, 0.45 highway). This noise was calibrated so that the paper's jerk-based rules fire at realistic rates. Lateral acceleration = v·yaw. Pitch = −0.035·a_x. gyro_y = 0.55·yaw (tilted phone mount). GPS comes from the integrated heading.
6. **Driver styles**: per-driver speed bias (−4 … +6 km/h) and braking / yaw gains.

`_mode` (the latent truth) is kept as `_true_mode` for diagnostics only and is **never** used as a feature or label.

## 2.3 Windowing (Stage 1)
- Fixed **10 s, non-overlapping** windows per trip (D1.1). 3,979 windows; 3,919 have ≥ 80 % of the expected 100 samples.
- Windows with fewer than 10 samples are dropped. Windows below 80 % are kept in the table but flagged for abstention.

## 2.4 Sensor features (24), computed per window
| Feature | Definition |
|---|---|
| speed_mean / std / max / min | km/h |
| speed_cv | std / (mean + 1) |
| ax_min / ax_max / ax_std | longitudinal acceleration, m/s² (ax_min = strongest deceleration) |
| accel_mag_mean / max | ‖(a_x, a_y, a_z)‖ |
| ay_abs_max | max lateral acceleration |
| yaw_abs_mean / max, yaw_std | gyro_z, rad/s |
| pitch_abs_max | rad |
| jerk_abs_mean / max, jerk_p95 | jerk_x = Δa_x / Δt, m/s³ |
| hard_brake_count, sudden_accel_count, swerve_count | number of detected events (below) |
| heading_change_deg | sum of absolute GPS bearing changes |
| frac_over_limit | share of samples above the road's limit (50 secondary / 80 highway, LTV, Islamabad) |
| is_highway | road type flag |

## 2.5 Traffic features (7), from Stage 2
Mean per-frame counts over the window's 10 frames: `tc_car, tc_motorcycle, tc_truck, tc_bus, tc_person`, plus `tc_total_vehicles` and `tc_two_wheeler_ratio` = motorcycles / vehicles. They are NaN when there is no video; XGBoost handles missing values natively.

## 2.6 Event detector (feeds both features and explanations)
| Event | Rule | Rationale |
|---|---|---|
| hard_brake | a_x < −3.0 m/s² for ≥ 0.3 s | common telematics threshold (~0.3 g); the duration filter removes pothole spikes |
| sudden_acceleration | a_x > +2.5 m/s² for ≥ 0.3 s | mirrors the paper's 2.5 m/s² accel threshold |
| swerve | \|yaw\| > 0.35 rad/s for ≥ 0.3 s while v > 15 km/h | separates lane-change jerks from parking manoeuvres |
| merging | episodes < 1 s apart are merged | one manoeuvre = one event |

Each event records its start/end (s), peak value with unit, and speed. **Only these events may be mentioned by the LLM** (guardrail G7).

## 2.7 Label regimes
**Rule labels**, the paper's Table 5 applied per row: speeding (> 70 km/h), sudden acceleration (jerk_x > 25, a_x > 2.5, pitch < −0.12), hard braking (jerk_x > 25, a_x < −2.5, pitch > 0.12), lane drifting (gyro_y > 0.6, 5–60 km/h) → *aggressive*. Sharp turn (gyro > 1.0) and inconsistent speed (jerk magnitude > 12, \|a_x\| < 0.3, 10–40 km/h) → *risky*. Everything else → *normal*. Window label: risky if ≥ 10 % of rows are risky, else aggressive if ≥ 30 % are aggressive, else normal (D1.4). Surrogate distribution: 72.3 / 18.1 / 9.6 % (paper: 61.7 / 26.3 / 12.0 % of rows).

**Session labels**: the trip's instructed behaviour, applied to every window. Distribution 42.3 / 31.3 / 26.4 %.

**Risk levels**: normal → low, aggressive → medium, risky → high (D1.5; this follows the paper's taxonomy, where Risky is the rarest and most dangerous class).
