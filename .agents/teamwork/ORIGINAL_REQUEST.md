# Original User Request

## Initial Request — 2026-12-14T17:10:13Z

Develop and integrate a "General Soldier Policy" — a general humanoid robot policy optimized for combat operations in the GNDM Unitree G1 MuJoCo simulation — where all manipulation is performed physically by the robot's actuators and limbs (pushing open doors with its hand, kicking down doors with its foot, and manipulating obstacles with zero external forces). Build an obstacle course to develop and evaluate the policy, capture GIFs of the entire process, and embed them in README.md.

Working directory: /home/sgk/Projects/GNDM
Integrity mode: development

Reference environment: Unitree G1 simulation and training workspace in Docker container `gndm-dev` (`.venv_sim` for MuJoCo simulation/offscreen EGL rendering, `.venv_train` for `mjlab` training on RTX 5070 8 GiB VRAM).

## Requirements

### R1. Physical Actuator & Limb Manipulation (Zero Cheat Forces)
Perform all manipulation strictly through the robot's physical actuators, limb contact, and torques: the robot must physically push open doors using its hand and kick down doors using its foot (never waving while external forces act). Remove and prohibit all external/cheat forces (`qfrc_applied`, `xfrc_applied`) on both the robot and all manipulated objects (doors, crates, obstacles), and ensure physical hand/limb collision geometry enables real contact interaction.

### R2. General Soldier Policy for Combat Operations
Develop and integrate a general humanoid policy optimized for combat operations within the GNDM simulation and repository. The policy architecture is left to the team, provided all combat operations, obstacle negotiation, and physical manipulation adhere strictly to R1.

### R3. Combat Obstacle Course
Build an obstacle course to develop and evaluate the General Soldier Policy, incorporating hand-pushed doors, foot-kicked doors, and combat movement/traversal obstacles. The specific course layout and physical door-kicking mechanism are left to the team.

### R4. Process GIFs and README Documentation
Capture GIFs documenting the entire process—including development/training progression, obstacle course traversal, physical hand door-pushing, physical foot door-kicking, and combat operations—and embed them clearly in `README.md`.

### R5. Hard Repository & Environment Constraints
Never modify `thirdparty/GR00T-WholeBodyControl` or `thirdparty/unitree_ros`, and leave `.venv_sim` untouched.

## Verification Resources
Use the existing simulation scripts (`sim/`), policy controllers (`policies/`), and `mjlab` training setup (`training/`) in `/home/sgk/Projects/GNDM`, along with automated verification scripts/tests for the obstacle course and physical contact checks.

## Acceptance Criteria

### Physical Manipulation & Zero Cheat Forces
- [ ] Automated check confirms zero `qfrc_applied` and zero `xfrc_applied` are applied to the robot and to all manipulated objects (doors, crates, obstacles) throughout simulation and obstacle course runs.
- [ ] MuJoCo simulation telemetry verifies non-zero physical contact forces between the robot's hand/upper limb and the door during hand-pushed door opening, resulting in the door opening without external forces.
- [ ] MuJoCo simulation telemetry verifies non-zero physical contact forces between the robot's foot/lower limb and the door during foot-kicked door breaching/opening, resulting in the door opening/breaching without external forces.

### General Soldier Policy & Obstacle Course
- [ ] Automated end-to-end simulation rollout demonstrates the General Soldier Policy completing the combat obstacle course (including hand-pushed door, foot-kicked door, combat operations, and obstacle traversal) without falling or stalling.
- [ ] Existing combat simulation and evaluation workflows in the repository run without regression.

### GIFs, README & Hard Constraints
- [ ] GIFs covering the full process (training/development progression, obstacle course traversal, hand door-pushing, foot door-kicking, and combat operations) are saved in the repository, embedded in `README.md`, and visually verified via agent inspection to show genuine physical contact (no contactless waving) and clear obstacle-course execution.
- [ ] Repository status confirms `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, and `.venv_sim` are completely unmodified.
