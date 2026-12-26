"""All simulation and algorithm parameters in one place.

Every value here is a modelling assumption of this study, not a measured property of a
real robot. Values that describe the Jackal robot must be checked against a cited source
before they are stated as such in the paper (see HANDOFF.md).
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RobotCfg:
    length: float = 0.508       # footprint length [m]   (Jackal outer size, to be verified)
    width: float = 0.430        # footprint width [m]    (Jackal outer size, to be verified)
    v_max: float = 2.0          # [m/s]  BARN Challenge speed limit
    v_min: float = 0.0          # no reverse in normal driving
    v_reverse: float = -0.3     # reverse speed used only by the escape behaviour [m/s]
    w_max: float = 3.0          # [rad/s]
    a_v: float = 3.0            # linear acceleration limit [m/s^2]
    a_w: float = 6.0            # angular acceleration limit [rad/s^2]

    @property
    def r_in(self):              # inscribed radius
        return 0.5 * min(self.length, self.width)

    @property
    def r_out(self):             # circumscribed radius
        return 0.5 * (self.length ** 2 + self.width ** 2) ** 0.5


@dataclass(frozen=True)
class SimCfg:
    dt: float = 0.1             # control period [s]
    substeps: int = 4           # integration / collision-check substeps per control period
    time_limit: float = 100.0   # BARN run.py timeout [s]
    goal_tol: float = 1.0       # BARN run.py success radius [m]
    start_yaw: float = 1.57     # BARN run.py initial yaw [rad]


@dataclass(frozen=True)
class LidarCfg:
    fov_deg: float = 270.0
    beams: int = 720
    range: float = 10.0


@dataclass(frozen=True)
class GridCfg:
    res: float = 0.05           # A* grid resolution [m]
    x_min: float = -5.0
    x_max: float = 0.5
    y_min: float = -0.5
    y_max: float = 14.0
    margin: float = 0.02        # extra inflation beyond the inscribed radius [m]
    replan_dev: float = 0.5     # replan if the robot is this far from the path [m]


@dataclass(frozen=True)
class DWACfg:
    nv: int = 9                 # velocity samples
    nw: int = 21                # angular-velocity samples
    horizon: float = 1.5        # prediction horizon [s]
    pred_dt: float = 0.1
    clear_cap: float = 0.6      # clearance beyond this counts as "free" [m]
    safety: float = 0.02        # a trajectory is admissible only if its footprint gap exceeds this [m]
    lookahead: float = 1.0      # local goal distance along the global path [m]
    # rotate-first shim for path following (after the Nav2 RotationShimController defaults):
    # rotate in place while the path heading is more than shim_on away, until within shim_off
    shim_on: float = 0.785      # [rad]
    shim_off: float = 0.3925    # [rad]
    shim_sample: float = 0.5    # distance along the path used to estimate its heading [m]
    shim_w: float = 1.8         # rotation speed [rad/s]
    # weights: heading (Fox et al., used only without a global path), goal distance,
    # path distance, clearance, velocity
    w_head: float = 1.0
    w_goal: float = 1.0
    w_path: float = 0.6
    w_clear: float = 0.8
    w_vel: float = 0.5


@dataclass(frozen=True)
class ProposedCfg:
    # (a) clearance-aware A*: step cost = length * (1 + lam * exp(-c / sigma)),
    #     c = clearance beyond the inflation radius (0 on the lethal boundary)
    lam: float = 3.0
    sigma: float = 0.15
    # (b) adaptive DWA: alpha = clip((c - c_lo) / (c_hi - c_lo), 0, 1) from local clearance c
    c_lo: float = 0.05
    c_hi: float = 0.50
    v_narrow: float = 0.6       # speed cap when alpha = 0 [m/s]
    # (c) escape behaviour
    stuck_time: float = 3.0     # window for progress check [s]
    stuck_dist: float = 0.15    # minimum progress inside that window [m]
    reverse_time: float = 1.0   # [s]
    virtual_r: float = 0.30     # radius of the temporary virtual obstacle [m]
    virtual_ttl: float = 10.0   # its lifetime [s]


@dataclass(frozen=True)
class APFCfg:
    k_att: float = 1.0
    k_rep: float = 0.08
    d0: float = 0.8             # repulsion influence distance [m]
    k_w: float = 3.0            # heading gain
    d_slow: float = 0.5         # slow down when clearance below this [m]


@dataclass(frozen=True)
class PPCfg:
    lookahead: float = 0.6      # [m]
    k_curv: float = 0.8         # v = v_max * min(1, k_curv / |curvature|)


@dataclass(frozen=True)
class Config:
    robot: RobotCfg = field(default_factory=RobotCfg)
    sim: SimCfg = field(default_factory=SimCfg)
    lidar: LidarCfg = field(default_factory=LidarCfg)
    grid: GridCfg = field(default_factory=GridCfg)
    dwa: DWACfg = field(default_factory=DWACfg)
    prop: ProposedCfg = field(default_factory=ProposedCfg)
    apf: APFCfg = field(default_factory=APFCfg)
    pp: PPCfg = field(default_factory=PPCfg)


CFG = Config()
