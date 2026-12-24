% collision_avoidance.lp - Rules R4.1-R4.5
% Covers: lateral/longitudinal clearance, cut-in, rear-end risk, side-swipe.
% Lateral/longitudinal math uses decimeter projections (/10) to stay within
% 32-bit integers. Squared comparisons are overflow-guarded below so no
% product can wrap at realistic plan/context coordinates.

% Default minimum lateral clearance, cm (R4.1).
min_lateral_clearance(100).
% Default minimum longitudinal gap, cm (R4.2).
min_longitudinal_gap(300).
% Default bare-trajectory collision threshold, cm^2 (5m).
default_collision_dist2(250000).

% === Overflow-safe arithmetic helpers (32-bit Clingo) ===
% Clingo integers wrap mod 2^32: a square/product above 2^31-1 turns
% negative and used to create phantom violations for isolated agents
% (e.g. 100 m behind/lateral). Compare signs where possible; otherwise
% guard every square so the evaluated value stays signed-32-bit.
%
% Realistic-domain guards (far beyond driving plans/maps):
%  - heading components |(Xh-X)/10|, |(Yh-Y)/10| <= 400 dm (40 m per
%    axis per timestep, >200 km/h diagonal) so H2 <= 320,000 and
%    dot/cross terms are bounded.
%  - relative offsets in dm <= 500,000 (50 km) so dot/cross sums stay
%    below 4e8.
%  - min_lateral_clearance in 10..500 cm -> ML in 1..50, so
%    ML^2*H2 <= 2,500 * 320,000 = 8e8 < INT32_MAX.
%  - squares are only evaluated for |x| <= 46340
%    (46340^2 = 2,147,395,600 <= INT32_MAX = 2,147,483,647); any larger
%    magnitude exceeds every guarded positive RHS/threshold below.
% Guards are written on raw coordinate expressions (not on intermediate
% range-bounded variables) to avoid needless grounder domain expansion.

% Heading vector in decimeter units and its squared length (guarded so
% HX*HX + HY*HY cannot wrap).
collision_heading(V, T, HX, HY, H2) :-
    pos(V, T, X, Y), pos(V, T2, Xh, Yh), T2 == T + 1, time(T),
    (Xh-X)/10 >= -400, (Xh-X)/10 <= 400,
    (Yh-Y)/10 >= -400, (Yh-Y)/10 <= 400,
    HX = (Xh-X)/10, HY = (Yh-Y)/10,
    H2 = HX*HX + HY*HY, H2 > 0.

% Signed projections of relative positions onto the heading (dm^2).
% P1/P2 are dot products only; they are never multiplied together.
longitudinal_projection(V1, V2, T, P1, P2) :-
    collision_heading(V1, T, HX, HY, _),
    pos(V1, T, X1, Y1), pos(V2, T, X2, Y2),
    pos(V1, T2, Xh, Yh), T2 == T + 1,
    (X1-X2)/10 >= -500000, (X1-X2)/10 <= 500000,
    (Y1-Y2)/10 >= -500000, (Y1-Y2)/10 <= 500000,
    (Xh-X2)/10 >= -500000, (Xh-X2)/10 <= 500000,
    (Yh-Y2)/10 >= -500000, (Yh-Y2)/10 <= 500000,
    P1 = HX*((X1-X2)/10) + HY*((Y1-Y2)/10),
    P2 = HX*((Xh-X2)/10) + HY*((Yh-Y2)/10).

% Longitudinal overlap along ego heading (decimeter units, R4.1).
% P1*P2 <= 0 is equivalent to opposite-or-zero signs; comparing signs
% directly avoids the 32-bit product overflow at ~100 m separation.
longitudinal_overlap(V1, V2, T) :-
    longitudinal_projection(V1, V2, T, P1, P2),
    P1 <= 0, P2 >= 0.
longitudinal_overlap(V1, V2, T) :-
    longitudinal_projection(V1, V2, T, P1, P2),
    P1 >= 0, P2 <= 0.

% === R4.1 Minimum Lateral Clearance ===
% |DY| < MinL  <=>  DY^2 < MinL^2 * H2 (normalized by heading length).
% Overflow-safe form: |DY| <= 46340 so DY*DY fits; ML^2*H2 fits by the
% domain guards above; larger |DY| cannot be below the bound.
violation(lateral_clearance, ego, V, T) :-
    collision_heading(ego, T, HX, HY, H2),
    pos(ego, T, X, Y), pos(V, T, X2, Y2), V != ego,
    (X2-X)/10 >= -500000, (X2-X)/10 <= 500000,
    (Y2-Y)/10 >= -500000, (Y2-Y)/10 <= 500000,
    (HY*((X2-X)/10) - HX*((Y2-Y)/10)) >= -46340,
    (HY*((X2-X)/10) - HX*((Y2-Y)/10)) <= 46340,
    DY = HY*((X2-X)/10) - HX*((Y2-Y)/10),
    min_lateral_clearance(MinL), MinL >= 10, MinL <= 500,
    ML = MinL/10, ML2 = ML*ML,
    DY*DY < ML2*H2,
    longitudinal_overlap(ego, V, T).

% Constraints: one-sided lateral exclusions (S17 attractor fix).
% Ego at or above the threat (Y >= Y2) keeps at least MinL above it;
% ego below it keeps at least MinL below it. Centered boxes are
% forbidden because the optimizer treats them as allowed regions.
% The conflict body is shared so the two heads ground it once.
lateral_conflict(ego, V, T, Y, Y2, MinL) :-
    collision_heading(ego, T, HX, HY, H2),
    pos(ego, T, X, Y), pos(V, T, X2, Y2), V != ego,
    (X2-X)/10 >= -500000, (X2-X)/10 <= 500000,
    (Y2-Y)/10 >= -500000, (Y2-Y)/10 <= 500000,
    (HY*((X2-X)/10) - HX*((Y2-Y)/10)) >= -46340,
    (HY*((X2-X)/10) - HX*((Y2-Y)/10)) <= 46340,
    DY = HY*((X2-X)/10) - HX*((Y2-Y)/10),
    min_lateral_clearance(MinL), MinL >= 10, MinL <= 500,
    ML = MinL/10, ML2 = ML*ML,
    DY*DY < ML2*H2,
    longitudinal_overlap(ego, V, T).
constraint_y_bounds(ego, T, Y2 + MinL, 1000000) :-
    lateral_conflict(ego, V, T, Y, Y2, MinL), Y >= Y2.
constraint_y_bounds(ego, T, -1000000, Y2 - MinL) :-
    lateral_conflict(ego, V, T, Y, Y2, MinL), Y < Y2.

% Range constraint: one-sided lateral corridor for a moving threat.
% The side is fixed from the ego/threat relation at T0; the open side
% is +/-1000000 cm. One shared aggregation body feeds both sides.
lateral_range_conflict(ego, V, T0, T1, Ye0, Yv0, YMin, YMax, MinL) :-
    vehicle(V), V != ego,
    min_lateral_clearance(MinL),
    T0 = #min { T : longitudinal_overlap(ego, V, T), time(T) },
    T1 = #max { T : longitudinal_overlap(ego, V, T), time(T) },
    T0 < T1,
    pos(ego, T0, _, Ye0), pos(V, T0, _, Yv0),
    YMin = #min { Y2 : pos(V, T, X2, Y2), longitudinal_overlap(ego, V, T),
                 time(T), T >= T0, T <= T1 },
    YMax = #max { Y2 : pos(V, T, X2, Y2), longitudinal_overlap(ego, V, T),
                 time(T), T >= T0, T <= T1 }.
constraint_y_bounds_range(ego, T0, T1, YMax + MinL, 1000000) :-
    lateral_range_conflict(ego, V, T0, T1, Ye0, Yv0, YMin, YMax, MinL),
    Ye0 >= Yv0.
constraint_y_bounds_range(ego, T0, T1, -1000000, YMin - MinL) :-
    lateral_range_conflict(ego, V, T0, T1, Ye0, Yv0, YMin, YMax, MinL),
    Ye0 < Yv0.

% === R4.2 Minimum Longitudinal Clearance (same-lane hard floor) ===
% Along-track separation (P-4): an adjacent-lane vehicle within 3 m
% Euclidean is R4.1's job, not this rule's. |D| < MinG (for MinG >= 0)
% is compared without squaring, so arbitrarily large gaps cannot wrap.
violation(longitudinal_clearance, ego, V, T) :-
    in_lane(ego, T, L), in_lane(V, T, L), V != ego,
    min_longitudinal_gap(MinG), longitudinal_gap(ego, V, T, D),
    MinG >= 0, D > -MinG, D < MinG, time(T).

% Constraint: one-sided hold-back bounds (P6 sweep finding, S17:
% a box centered on the threat is an attractor for a closest-point
% optimizer, not a repeller -- QP moved ego TOWARD the lead and no
% pure-QP fix was possible). Signed longitudinal_gap gives the side
% (conventions: + = threat ahead): cap ego short of an ahead threat,
% floor ego ahead of a behind threat. Bounds use +-1000000 cm
% (+-10 km, int32-safe) for the open side.
constraint_x_bounds(ego, T, -1000000, X2-MinG) :-
    in_lane(ego, T, L), in_lane(V, T, L), V != ego,
    pos(ego, T, X, Y), pos(V, T, X2, Y2),
    min_longitudinal_gap(MinG), longitudinal_gap(ego, V, T, D), D > 0,
    MinG >= 0, D < MinG, time(T).
constraint_x_bounds(ego, T, X2+MinG, 1000000) :-
    in_lane(ego, T, L), in_lane(V, T, L), V != ego,
    pos(ego, T, X, Y), pos(V, T, X2, Y2),
    min_longitudinal_gap(MinG), longitudinal_gap(ego, V, T, D), D < 0,
    MinG >= 0, D > -MinG, time(T).

% === R4.3 Cut-In Detection (hazard: externally caused) ===
% Squared proximity computed directly from pos/4 with |DX|, |DY| <= 300 m
% (30000 cm): outside that box DX^2+DY^2 > 9e8, far above the 8 m
% (640000) and 5 m (250000) thresholds; inside, the sum is <= 1.8e9.
hazard(cut_in, V, T) :-
    in_lane(V, T, L), in_lane(V, T2, L2), T2 == T - 1, L != L2,
    in_lane(ego, T, L), time(T), T > 0,
    pos(ego, T, X1, Y1), pos(V, T, X2, Y2), V != ego,
    X1-X2 >= -30000, X1-X2 <= 30000,
    Y1-Y2 >= -30000, Y1-Y2 <= 30000,
    (X1-X2)*(X1-X2) + (Y1-Y2)*(Y1-Y2) < 640000.

% Constraint: speed cap to open gap for cut-in vehicle
constraint_v_max(ego, T, 500) :-
    in_lane(V, T, L), in_lane(V, T2, L2), T2 == T - 1, L != L2,
    in_lane(ego, T, L), time(T), T > 0,
    pos(ego, T, X1, Y1), pos(V, T, X2, Y2), V != ego,
    X1-X2 >= -30000, X1-X2 <= 30000,
    Y1-Y2 >= -30000, Y1-Y2 <= 30000,
    (X1-X2)*(X1-X2) + (Y1-Y2)*(Y1-Y2) < 640000.

% === R4.4 Rear-End Collision Risk (hazard: ego braking endangers follower) ===
% Hard ego deceleration (accel-vector magnitude^2 > 300^2) while a
% follower is closer than its own speed warrants (D^2 < SV2).
% D^2 is only formed for |D| <= 46340; larger D squared exceeds INT32_MAX
% >= SV2, so it can never satisfy the inequality.
hazard(rear_end_risk, ego, T) :-
    velocity(ego, T, VX1, VY1), velocity(ego, T2, VX2, VY2), T2 == T + 1,
    AX = VX2 - VX1, AY = VY2 - VY1, AX*AX + AY*AY > 90000,
    following_gap(V, ego, T, D), speed2(V, T, SV2),
    D >= -46340, D <= 46340, SV2 > 0, D*D < SV2, time(T).

% Constraint: accel cap to avoid endangering follower
constraint_a_max(ego, T, 300) :-
    velocity(ego, T, VX1, VY1), velocity(ego, T2, VX2, VY2), T2 == T + 1,
    AX = VX2 - VX1, AY = VY2 - VY1, AX*AX + AY*AY > 90000,
    following_gap(V, ego, T, D), speed2(V, T, SV2),
    D >= -46340, D <= 46340, SV2 > 0, D*D < SV2, time(T).

% === R4.5 Side-Swipe Risk (converging trajectories, decimeter units) ===
% 150cm convergence threshold: 150/10 = 15, squared = 225.
hazard(sideswipe_risk, ego, V, T) :-
    pos(ego, T, X0, Y0), pos(ego, T2, X1, Y1), T2 == T + 1,
    predicted_pos(V, T, X2, Y2), predicted_pos(V, T2, X3, Y3), time(T),
    S0 = ((X0-X2)/10)*((X0-X2)/10) + ((Y0-Y2)/10)*((Y0-Y2)/10),
    S1 = ((X1-X3)/10)*((X1-X3)/10) + ((Y1-Y3)/10)*((Y1-Y3)/10),
    S1 < S0, S1 < 225.

% Constraints: one-sided lateral exclusions for converging trajectory.
sideswipe_conflict(ego, V, T, Y0, Y2) :-
    pos(ego, T, X0, Y0), pos(ego, T2, X1, Y1), T2 == T + 1,
    predicted_pos(V, T, X2, Y2), predicted_pos(V, T2, X3, Y3), time(T),
    S0 = ((X0-X2)/10)*((X0-X2)/10) + ((Y0-Y2)/10)*((Y0-Y2)/10),
    S1 = ((X1-X3)/10)*((X1-X3)/10) + ((Y1-Y3)/10)*((Y1-Y3)/10),
    S1 < S0, S1 < 225.
constraint_y_bounds(ego, T, Y2 + 150, 1000000) :-
    sideswipe_conflict(ego, V, T, Y0, Y2), Y0 >= Y2.
constraint_y_bounds(ego, T, -1000000, Y2 - 150) :-
    sideswipe_conflict(ego, V, T, Y0, Y2), Y0 < Y2.

% === Default bare-trajectory collision rule (no map facts needed) ===
% Any tracked agent within 5m of ego at any timestep. This is the
% no-map fallback only: when lanes are mapped, R4.1/R4.2 are the
% precise clearance rules, and a 5m circle around adjacent-lane
% traffic would flag normal passing/merging as a collision.
violation(collision_avoidance, ego, V, T) :-
    not lane(_, _, _, _, _),
    pos(ego, T, X1, Y1), pos(V, T, X2, Y2), V != ego, time(T),
    X1-X2 >= -30000, X1-X2 <= 30000,
    Y1-Y2 >= -30000, Y1-Y2 <= 30000,
    (X1-X2)*(X1-X2) + (Y1-Y2)*(Y1-Y2) < 250000.

% Constraints: one-sided 5m clearances from any tracked agent.
bare_conflict(ego, V, T, X, Y, X2, Y2) :-
    not lane(_, _, _, _, _),
    pos(ego, T, X, Y), pos(V, T, X2, Y2), V != ego,
    time(T),
    X-X2 >= -30000, X-X2 <= 30000,
    Y-Y2 >= -30000, Y-Y2 <= 30000,
    (X-X2)*(X-X2) + (Y-Y2)*(Y-Y2) < 250000.
constraint_x_bounds(ego, T, -1000000, X2 - 500) :-
    bare_conflict(ego, V, T, X, Y, X2, Y2), X <= X2.
constraint_x_bounds(ego, T, X2 + 500, 1000000) :-
    bare_conflict(ego, V, T, X, Y, X2, Y2), X > X2.
constraint_y_bounds(ego, T, Y2 + 500, 1000000) :-
    bare_conflict(ego, V, T, X, Y, X2, Y2), Y >= Y2.
constraint_y_bounds(ego, T, -1000000, Y2 - 500) :-
    bare_conflict(ego, V, T, X, Y, X2, Y2), Y < Y2.
