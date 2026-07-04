"""MuJoCo wrapper: Panda arm + translational-only operational space
controller (Khatib OSC), used to make the physical robot's Cartesian
acceleration track whatever acceleration the impedance/game model (eq. 3-5
of the paper) prescribes.
"""
import numpy as np
import mujoco


class PandaOSC:
    def __init__(self, model_path, ee_site_name="attachment_site", home_key="home",
                 kp_null=10.0, kd_null=4.0, reg_eps=1e-6):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, home_key)
        mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        mujoco.mj_forward(self.model, self.data)

        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)
        self.nv = self.model.nv
        self.q_posture = self.data.qpos.copy()  # nullspace target = home posture
        self.kp_null = kp_null
        self.kd_null = kd_null
        self.reg_eps = reg_eps
        self._renderer = None

    # ---- state readout ----
    def ee_position(self):
        return self.data.site_xpos[self.site_id].copy()

    def ee_jacobian_pos(self):
        Jp = np.zeros((3, self.nv))
        Jr = np.zeros((3, self.nv))
        mujoco.mj_jacSite(self.model, self.data, Jp, Jr, self.site_id)
        return Jp

    def ee_velocity(self, Jp=None):
        if Jp is None:
            Jp = self.ee_jacobian_pos()
        return Jp @ self.data.qvel

    def mass_matrix(self):
        M = np.zeros((self.nv, self.nv))
        mujoco.mj_fullM(self.model, M, self.data.qM)
        return M

    def manipulability(self, Jp=None):
        if Jp is None:
            Jp = self.ee_jacobian_pos()
        return float(np.sqrt(max(np.linalg.det(Jp @ Jp.T), 0.0)))

    # ---- control ----
    def compute_torque(self, xddot_cmd):
        """Khatib operational-space control, translational task only, with a
        light nullspace posture regularizer for the redundant DOF.
        """
        Jp = self.ee_jacobian_pos()
        M = self.mass_matrix()
        Minv = np.linalg.inv(M)

        Lambda_inv = Jp @ Minv @ Jp.T + self.reg_eps * np.eye(3)
        Lambda = np.linalg.inv(Lambda_inv)

        F_task = Lambda @ xddot_cmd
        tau_task = Jp.T @ F_task

        Jbar_T = Minv @ Jp.T @ Lambda  # dynamically-consistent pseudo-inverse transpose
        N = np.eye(self.nv) - Jp.T @ Jbar_T.T

        tau_posture = -self.kp_null * (self.data.qpos - self.q_posture) - self.kd_null * self.data.qvel
        tau_null = N.T @ tau_posture

        tau = tau_task + self.data.qfrc_bias + tau_null
        return tau, Jp

    def step(self, tau):
        self.data.ctrl[:] = tau
        mujoco.mj_step(self.model, self.data)

    # ---- offscreen rendering (for video export) ----
    def render_frame(self, camera="side", width=640, height=480):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()
