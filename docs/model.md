# The linear bicycle model: from physical parameters to A, B

Reference: Rajamani (2012), ch. 2; full entry in the README's References.
Implementation: [model.py](../src/whoisdriving/model.py).

## Physical parameters (`VehicleParams`)

| symbol | meaning                         | value   | unit     |
|--------|---------------------------------|---------|----------|
| m      | vehicle mass                    | 1500    | kg       |
| Iz     | yaw moment of inertia           | 2500    | kg m^2   |
| a      | CoG to front axle                | 1.2     | m        |
| b      | CoG to rear axle                 | 1.6     | m        |
| Cf     | front axle cornering stiffness  | 8.0e4   | N/rad    |
| Cr     | rear axle cornering stiffness   | 8.0e4   | N/rad    |
| vx     | longitudinal speed (constant)   | 20.0    | m/s      |

Cf = Cr here (same cornering stiffness front and rear). This does *not* make the vehicle
neutral-steering: that condition is a*Cf = b*Cr, and a != b (1.2 vs 1.6 m) here, so a*Cf
(96000 N) != b*Cr (128000 N).

## State and input

    x = (e_y, psi, v_y, r) in R^4,   u = delta in R

| component | meaning                                   | unit   |
|-----------|--------------------------------------------|--------|
| e_y       | lateral offset from the target lane centre | m      |
| psi       | heading error relative to the road          | deg    |
| v_y       | lateral (sideslip) velocity                 | m/s    |
| r         | yaw rate                                     | deg/s  |
| delta     | road-wheel steering angle (input)            | deg    |

psi, r and delta are kept in degrees, not radians, purely so that the identified cost weights
q_psi, q_r, rho stay of order 1. This has no physical meaning; it is undone by
explicit pi/180 factors (`DEG` in the code) wherever a degree quantity meets the physics below,
which is derived in radians.

## Assumptions

- Constant longitudinal speed vx (lateral dynamics only, vx is not a state).
- Small angles: sin(angle) ~ angle, cos(angle) ~ 1.
- Linear tyre model: each axle's lateral force is proportional to its slip angle.

## 1. Tyre forces (linear tyre model)

A tyre is like a stiff rubber spring in the contact patch: once it is twisted a little relative
to the direction it is actually travelling, it pushes back sideways, proportionally to that
twist angle (for small angles). That twist angle is the **slip angle** alpha: the difference
between where the wheel points and where it actually moves.

    F_yf = Cf * alpha_f          (front axle lateral force)
    F_yr = Cr * alpha_r          (rear axle lateral force)

### Why alpha has this particular form

The front and rear axles are not at the CoG, so they do not have the CoG's velocity (vx, v_y):
a point at distance a ahead of the CoG also picks up a sideways velocity a*r from the body's
own rotation (yaw rate r), and a point at distance b behind picks up -b*r (opposite sign,
behind the pivot):

                              v_y (sideslip velocity)
                               ^
                               |
       delta (front wheel  \   |
        steer angle)        \  |
                              \|
    ----o======================o========o----> vx (forward, body axis)
        |          a           |    b    |
        |<-------------------->|<------->|
     front axle               CoG      rear axle
     (point P_f)          (vx, v_y, r)  (point P_r)

    lateral velocity of P_f (offset +a from CoG) = v_y + a*r
    lateral velocity of P_r (offset -b from CoG) = v_y - b*r

For small angles, the *heading* of a velocity vector relative to the body axis is just
(lateral velocity)/vx. The slip angle is the wheel heading minus that velocity heading:

    front wheel points at delta (steered)   =>  alpha_f = delta - (v_y + a*r)/vx
    rear wheel points at 0 (not steered)    =>  alpha_r =    0  - (v_y - b*r)/vx

    alpha_f = delta - (v_y + a*r) / vx
    alpha_r = -(v_y - b*r) / vx

## 2. Newton's second law

Lateral translation (CoG frame, v_x constant):

    m * (v_y_dot + vx*r) = F_yf + F_yr

Rotation about the CoG (front force has lever arm a, rear force has lever arm b, opposite sign):

    Iz * r_dot = a*F_yf - b*F_yr

## 3. Substituting the tyre forces

    v_y_dot = -(Cf+Cr)/(m*vx) * v_y - ( vx + (a*Cf - b*Cr)/(m*vx) ) * r + (Cf/m) * delta

    r_dot   = -(a*Cf - b*Cr)/(Iz*vx) * v_y - (a^2*Cf + b^2*Cr)/(Iz*vx) * r + (a*Cf/Iz) * delta

These two lines are in radians (psi, r, delta all in rad) at this stage.

## 4. Kinematic equations

    e_y_dot = vx*psi + v_y        (lateral drift: heading error + sideslip)
    psi_dot = r                   (yaw rate is the heading rate, by definition)

## 5. Degree scaling

psi, r, delta are stored in degrees; the four equations above are in radians. Each term mixing
a "radian-native" quantity (vx, m, Iz, a, b, Cf, Cr) with a degree-native state (psi, r, delta)
picks up a `DEG = pi/180` factor at the point where the unit actually changes:

- e_y_dot row: factor `DEG` on psi (converts psi to rad before multiplying by vx).
- v_y_dot row: factor `DEG` on r (same reason).
- r_dot row: factor `1/DEG` on v_y (the rad/s result of step 3 is converted back to deg/s).
- r_dot row (r term) and B's last entry: no explicit `DEG`, because the input-side conversion
  (delta deg -> rad) and the output-side conversion (rad/s -> deg/s) cancel exactly.

This is unit bookkeeping only; it introduces no new physics.

## Resulting matrices

    dx/dt = A x + B u,   A in R^{4x4},   B in R^4,   x in R^4,   u in R

    A = [ 0     vx*DEG   1      0       ]
        [ 0     0        0      1       ]
        [ 0     0        a11    a12*DEG ]
        [ 0     0        a21/DEG  a22   ]

    B = [ 0,  0,  Cf/m*DEG,  a*Cf/Iz ]

with

    a11 = -(Cf+Cr)/(m*vx)
    a12 = -vx - (a*Cf - b*Cr)/(m*vx)
    a21 = -(a*Cf - b*Cr)/(Iz*vx)
    a22 = -(a^2*Cf + b^2*Cr)/(Iz*vx)

Built in [bicycle_matrices()](../src/whoisdriving/model.py). Row i of A x + B u is d(x_i)/dt, in
the unit of x_i (m/s, deg/s, m/s^2, deg/s^2 for e_y, psi, v_y, r respectively). Each entry of A
and B carries whatever unit makes that true; entries multiplying a degree-native state (psi, r)
or the degree-native input (delta) absorb a DEG (or 1/DEG) factor for exactly that reason.

## Numerical values at the reference operating point

Output of `bicycle_matrices()` with the parameters above (vx = 20 m/s), as printed by the
interpreter, not retyped by hand:

    A = [[ 0.      0.3491   1.      0.    ]
         [ 0.      0.       0.      1.    ]
         [ 0.      0.      -5.3333 -0.3304]
         [ 0.      0.      36.6693 -6.4   ]]
    B = [ 0.      0.       0.9308  38.4   ]

(intermediate, radian-based coefficients: a11 = -5.333 1/s, a12 = -18.933, a21 = 0.64, a22 = -6.4;
A[2,3] = a12*DEG and A[3,2] = a21/DEG are the degree-scaled versions that appear in the matrix.)

Do not hardcode these numbers in the README ; this file is implementation documentation, regenerate with `bicycle_matrices()` if the
parameters change.

## mu(A): a diagnostic, not part of the identification pipeline

`lognorm(A)` and `optimal_diagonal_scaling(A)` (in model.py) compute the logarithmic norm
mu(A) = lambda_max((A+A^T)/2) and find a diagonal change of variables that drives it from about
12.3 down to about 0 (see `scripts/quickstart.py`'s first printed line). This is only a
diagnostic printed at the top of `quickstart.py`: the scaling is not applied anywhere in
`adjoint.py` or `inverse.py`, which solve the adjoint equation on the original (A, B) directly.
In practice the two schemes (dG0, cG1) are implicit linear recursions that run regardless of
mu(A)'s sign, and their behaviour is checked empirically (orders 1 and 2, see
`tests/test_adjoint.py` and `scripts/convergence.py`).
