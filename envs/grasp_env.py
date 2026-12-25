import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data
import time


class RoboticGraspEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    JOINT_REST  = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.2, 0.785, 0.04, 0.04])
    JOINT_LOWER = np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-0.0175,-2.8973,0.0,0.0])
    JOINT_UPPER = np.array([ 2.8973, 1.7628, 2.8973,-0.0698, 2.8973, 3.7525, 2.8973,0.04,0.04])
    TABLE_HEIGHT  = 0.625
    EE_LINK       = 11
    FINGER_JOINTS = [9, 10]

    def __init__(self, render_mode=None, max_steps=500):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps   = max_steps
        self._step_count = 0
        self._physics_client = None
        self._robot  = None
        self._object = None
        self._grasped   = False
        self._grasp_constraint = None
        self._pos_scale = 0.06

        self.action_space = spaces.Box(low=-1., high=1., shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32)
        self._connect()

    def _connect(self):
        if self._physics_client is not None:
            try: p.disconnect(self._physics_client)
            except: pass
        mode = p.GUI if self.render_mode == "human" else p.DIRECT
        self._physics_client = p.connect(mode)
        pid = self._physics_client
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=pid)
        p.setGravity(0, 0, -9.81, physicsClientId=pid)
        p.setTimeStep(1./240., physicsClientId=pid)
        if self.render_mode == "human":
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=pid)
            p.resetDebugVisualizerCamera(
                cameraDistance=1.2,        # camera ki doori
                cameraYaw=45,              # left-right angle
                cameraPitch=-30,           # upar se dekhne ka angle
                cameraTargetPosition=[0.5, 0.0, self.TABLE_HEIGHT + 0.15],  # table ke center ke upar
                physicsClientId=pid
            )

    def _load_scene(self):
        pid = self._physics_client
        p.loadURDF("plane.urdf", physicsClientId=pid)
        # Table
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.3,0.3,0.3], physicsClientId=pid)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.3,0.3,0.3],
                                  rgbaColor=[0.76,0.60,0.42,1.0], physicsClientId=pid)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                          baseVisualShapeIndex=vis, basePosition=[0.5,0.,0.3], physicsClientId=pid)
        # Robot
        self._robot = p.loadURDF("franka_panda/panda.urdf", basePosition=[0.,0.,0.],
                                  useFixedBase=True, physicsClientId=pid)
        self._reset_robot()

    def _reset_robot(self):
        pid = self._physics_client
        for i, angle in enumerate(self.JOINT_REST):
            p.resetJointState(self._robot, i, angle, physicsClientId=pid)
        for i in range(7):
            p.setJointMotorControl2(self._robot, i, p.POSITION_CONTROL,
                                    targetPosition=self.JOINT_REST[i], force=500, physicsClientId=pid)
        for fi in self.FINGER_JOINTS:
            p.setJointMotorControl2(self._robot, fi, p.POSITION_CONTROL,
                                    targetPosition=0.04, force=100, physicsClientId=pid)

    def _spawn_object(self):
        pid = self._physics_client
        if self._object is not None:
            p.removeBody(self._object, physicsClientId=pid)
            self._object = None
        self._obj_x = float(np.random.uniform(0.47, 0.53))
        self._obj_y = float(np.random.uniform(-0.03, 0.03))
        color = [float(np.random.uniform(0.2,1.0)) for _ in range(3)] + [1.0]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.025,0.025,0.025], physicsClientId=pid)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.025,0.025,0.025],
                                  rgbaColor=color, physicsClientId=pid)
        self._object = p.createMultiBody(
            baseMass=0.1, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
            basePosition=[self._obj_x, self._obj_y, self.TABLE_HEIGHT + 0.04], physicsClientId=pid)
        p.changeDynamics(self._object, -1, lateralFriction=5.0, physicsClientId=pid)

    def _get_ee_state(self):
        s = p.getLinkState(self._robot, self.EE_LINK, physicsClientId=self._physics_client)
        return np.array(s[4], dtype=np.float32), np.array(s[5], dtype=np.float32)

    def _get_fingers(self):
        return np.array([p.getJointState(self._robot, fi, physicsClientId=self._physics_client)[0]
                         for fi in self.FINGER_JOINTS], dtype=np.float32)

    def _get_obj_state(self):
        pos, orn = p.getBasePositionAndOrientation(self._object, physicsClientId=self._physics_client)
        return np.array(pos, dtype=np.float32), np.array(orn, dtype=np.float32)

    def _get_obs(self):
        ee_pos, ee_orn   = self._get_ee_state()
        fingers          = self._get_fingers()
        obj_pos, obj_orn = self._get_obj_state()
        return np.concatenate([ee_pos, ee_orn, fingers, obj_pos, obj_orn, obj_pos-ee_pos]).astype(np.float32)
    def is_grasped(self):
        return self._grasped
    
    def _compute_reward(self, obs):
        ee_pos  = obs[0:3]
        obj_pos = obs[9:12]

        dist = np.linalg.norm(ee_pos - obj_pos)

        # --- Reach reward ---
        reward = -dist * 3.0

        if dist < 0.2:
            reward += 2
        if dist < 0.1:
            reward += 5
        if dist < 0.05:
            reward += 10

        # --- Grasp bonus ---
        if self._grasped:
            reward += 30

        # --- Lift reward ---
        height = obj_pos[2] - self.TABLE_HEIGHT
        if self._grasped:
            reward += height * 30

        # --- Success condition ---
        terminated = False
        if self._grasped and obj_pos[2] > self.TABLE_HEIGHT + 0.20:
            reward += 200
            terminated = True

        # --- Failure ---
        if obj_pos[2] < 0.2:
            reward -= 10
            terminated = True

        reward -= 0.002  # time penalty

        return reward, terminated

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        pid = self._physics_client
        p.resetSimulation(physicsClientId=pid)
        p.setGravity(0, 0, -9.81, physicsClientId=pid)
        p.setTimeStep(1./240., physicsClientId=pid)
        self._object = None
        self._grasped = False
        if self._grasp_constraint is not None:
            try:
                p.removeConstraint(self._grasp_constraint, physicsClientId=pid)
            except:
                pass
            self._grasp_constraint = None
        self._load_scene()
        self._spawn_object()

        target_pos = [self._obj_x, self._obj_y, self.TABLE_HEIGHT + 0.25]
        ee_pos, ee_orn = self._get_ee_state()

        ik = p.calculateInverseKinematics(
            self._robot,
            self.EE_LINK,
            target_pos,
            ee_orn.tolist()
        )

        # ✅ physics based movement
        for i in range(7):
            p.setJointMotorControl2(
                self._robot, i,
                p.POSITION_CONTROL,
                targetPosition=ik[i],
                force=500,
                physicsClientId=pid
            )

        # gripper open
        for fi in self.FINGER_JOINTS:
            p.setJointMotorControl2(
                self._robot, fi,
                p.POSITION_CONTROL,
                targetPosition=0.04,
                force=100,
                physicsClientId=pid
            )

        # simulation
        for _ in range(50):
            p.stepSimulation(physicsClientId=pid)

        self._step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        pid = self._physics_client
        action = np.clip(action, -1., 1.)
        ee_pos, ee_orn = self._get_ee_state()
        obj_pos, _     = self._get_obj_state()

        # --- Finger target from action ---
        finger_target = (action[3]+1.)/2.*0.04
        for fi in self.FINGER_JOINTS:
            p.setJointMotorControl2(
                self._robot, fi, p.POSITION_CONTROL,
                targetPosition=finger_target, force=500, physicsClientId=pid
            )

        # --- Arm target ---
        target_pos = np.clip(ee_pos + action[:3]*self._pos_scale,
                             [0.25,-0.40,0.30],[0.80,0.40,0.90]).tolist()
        ik = p.calculateInverseKinematics(
            self._robot, self.EE_LINK, target_pos, ee_orn.tolist(),
            lowerLimits=self.JOINT_LOWER[:7].tolist(),
            upperLimits=self.JOINT_UPPER[:7].tolist(),
            jointRanges=(self.JOINT_UPPER[:7]-self.JOINT_LOWER[:7]).tolist(),
            restPoses=self.JOINT_REST[:7].tolist(), physicsClientId=pid
        )
        for i in range(7):
            p.setJointMotorControl2(
                self._robot, i, p.POSITION_CONTROL,
                targetPosition=ik[i], force=500, physicsClientId=pid
            )

        # --- Check grasp ---
        if not self._grasped:
            f1 = np.array(p.getLinkState(self._robot, self.FINGER_JOINTS[0], physicsClientId=pid)[4])
            f2 = np.array(p.getLinkState(self._robot, self.FINGER_JOINTS[1], physicsClientId=pid)[4])

            finger_center = (f1 + f2) / 2.0

            dist = np.linalg.norm(finger_center - obj_pos)

            # 🔥 relaxed condition (IMPORTANT)
            on_table = obj_pos[2] < self.TABLE_HEIGHT + 0.08
            if dist < 0.06 and finger_target < 0.03 and on_table:
                self._grasped = True

                self._grasp_constraint = p.createConstraint(
                    self._robot,
                    self.EE_LINK,
                    self._object,
                    -1,
                    p.JOINT_FIXED,
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    physicsClientId=pid
                )

                print("GRASP SUCCESS", flush=True)

        # --- Step simulation ---
        for _ in range(4): p.stepSimulation(physicsClientId=pid)
        self._step_count += 1
        obs = self._get_obs()
        reward, terminated = self._compute_reward(obs)

        return obs, reward, terminated, self._step_count>=self.max_steps, {"step":self._step_count}

    def render(self):
        return None

    def close(self):
        if self._physics_client is not None:
            try: p.disconnect(self._physics_client)
            except: pass
            self._physics_client = None  