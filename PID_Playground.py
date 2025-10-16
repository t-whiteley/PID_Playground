import math
import random
import numpy as np
import pygame
from scipy import signal
from dataclasses import dataclass


# -----------------------------
# Pygame setup & UI constants
# -----------------------------
pygame.init()
info = pygame.display.Info()
SAFE_W = int(info.current_w * 0.94)
SAFE_H = int(info.current_h * 0.92)
BASE_W, BASE_H = 1400, 860

WIDTH  = min(BASE_W, SAFE_W)
HEIGHT = min(BASE_H, SAFE_H)

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Control Systems Demo — G(s), C(s), L(jω), r(t)")
clock = pygame.time.Clock()

# Fonts
FONT  = pygame.font.SysFont("consolas", 14)
BIG   = pygame.font.SysFont("consolas", 18)
GIANT = pygame.font.SysFont("consolas", 72)
SMALL = pygame.font.SysFont("consolas", 12)

# Colours
COLOR_BG = (18, 18, 22)
COLOR_PANEL = (30, 32, 36)
COLOR_ACCENT = (80, 160, 255)
COLOR_TEXT = (220, 220, 225)
COLOR_SUB = (150, 150, 160)
COLOR_OK = (90, 200, 90)
COLOR_WARN = (255, 180, 90)
COLOR_BTN = (50, 54, 58)
COLOR_BTN_ACTIVE = (70, 100, 170)
COLOR_INPUT_BG = (26, 28, 32)
COLOR_INPUT_BORDER = (90, 94, 98)
COLOR_INPUT_FOCUS = (120, 160, 220)

# Layout (spaced to avoid overlap)
ROW_H = 56
ROW_GAP = 8
TOP_H = ROW_H*3 + ROW_GAP*2

BOTBAR_H = 68
PANEL_W = 250
PANEL_H = 120

LEFT_W = 460
LEFT_AREA = pygame.Rect(12, TOP_H + 10, LEFT_W, HEIGHT - TOP_H - BOTBAR_H - 22)
SIM_AREA  = pygame.Rect(LEFT_AREA.right + 12, TOP_H + 10,
                        WIDTH - (LEFT_AREA.width + 36),
                        HEIGHT - TOP_H - BOTBAR_H - 22)

TOGGLE_COL_X   = SIM_AREA.right - PANEL_W - 12
TOGGLE_START_Y = SIM_AREA.top + 190
TOGGLE_W, TOGGLE_H, TOGGLE_GAP = 160, 24, 8

# -----------------------------
# Basic UI
# -----------------------------
@dataclass
class Button:
    rect: pygame.Rect
    label: str
    active: bool = False
    def draw(self, surf):
        base = COLOR_BTN_ACTIVE if self.active else COLOR_BTN
        pygame.draw.rect(surf, base, self.rect, border_radius=10)
        pygame.draw.rect(surf, (90, 94, 98), self.rect, width=2, border_radius=10)
        text = FONT.render(self.label, True, (255, 255, 255))
        surf.blit(text, (self.rect.centerx - text.get_width()//2,
                         self.rect.centery - text.get_height()//2))
    def handle(self, event):
        return (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and self.rect.collidepoint(event.pos))

@dataclass
class Toggle:
    rect: pygame.Rect
    label: str
    active: bool = False
    def draw(self, surf):
        box = pygame.Rect(self.rect.x, self.rect.y, 24, 24)
        pygame.draw.rect(surf, COLOR_BTN, box, border_radius=6)
        pygame.draw.rect(surf, (90, 94, 98), box, width=2, border_radius=6)
        if self.active:
            inner = box.inflate(-8, -8)
            pygame.draw.rect(surf, COLOR_BTN_ACTIVE, inner, border_radius=4)
        text = FONT.render(self.label, True, COLOR_TEXT)
        surf.blit(text, (box.right + 10, box.y + (box.h - text.get_height()) // 2))
    def handle(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            box = pygame.Rect(self.rect.x, self.rect.y, 24, 24)
            lab = pygame.Rect(box.right + 8, box.y, FONT.size(self.label)[0] + 8, box.h)
            if box.union(lab).collidepoint(event.pos):
                self.active = not self.active
                return True
        return False

class TextInput:
    def __init__(self, rect: pygame.Rect, initial: str = ""):
        self.rect = rect
        self.text = initial
        self.focus = False
        self.caret_visible = True
        self.caret_timer = 0.0
    def draw(self, surf):
        pygame.draw.rect(surf, COLOR_INPUT_BG, self.rect, border_radius=6)
        border_col = COLOR_INPUT_FOCUS if self.focus else COLOR_INPUT_BORDER
        pygame.draw.rect(surf, border_col, self.rect, width=2, border_radius=6)
        label = FONT.render(self.text, True, COLOR_TEXT)
        surf.blit(label, (self.rect.x + 6, self.rect.y + 5))
        if self.focus:
            self.caret_timer += 1/60
            if self.caret_timer > 0.5:
                self.caret_visible = not self.caret_visible
                self.caret_timer = 0.0
            if self.caret_visible:
                cx = self.rect.x + 6 + label.get_width() + 1
                cy = self.rect.y + 5
                pygame.draw.line(surf, COLOR_TEXT, (cx, cy), (cx, cy + label.get_height()), 1)
    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.focus = self.rect.collidepoint(event.pos)
            return self.focus
        if not self.focus: return False
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                self.focus = False; return True
            elif event.key == pygame.K_BACKSPACE:
                self.text = self.text[:-1]; return True
            else:
                ch = event.unicode
                if ch and (ch.isdigit() or ch in ".-+eE*/() sS"):
                    self.text += ch; return True
        return False
    def get_float(self, default=0.0):
        try: return float(self.text)
        except ValueError: return default
    def set_float(self, val: float, fmt="{:.4f}"):
        self.text = fmt.format(val)

# -----------------------------
# References r(t)
# -----------------------------
class Reference:
    def __init__(self): self.t = 0.0
    def reset(self): self.t = 0.0
    def step(self, dt): self.t += dt
    def value(self): return 0.0

class RefImpulse(Reference):
    def __init__(self, magnitude=90.0, width=0.05):
        super().__init__(); self.magnitude = magnitude; self.width = width
    def value(self):
        return self.magnitude if 0.2 <= self.t <= 0.2 + self.width else 0.0

class RefStep(Reference):
    def __init__(self, magnitude=80.0):
        super().__init__(); self.magnitude = magnitude
    def value(self):
        return self.magnitude if self.t >= 0.2 else 0.0

class RefRamp(Reference):
    def __init__(self, slope=80.0):
        super().__init__(); self.slope = slope
    def value(self):
        return max(0.0, (self.t - 0.2) * self.slope)

class RefQuadratic(Reference):
    def __init__(self, accel=90.0):
        super().__init__(); self.accel = accel
    def value(self):
        t = max(0.0, self.t - 0.2); return 0.5 * self.accel * t * t

class RefSine(Reference):
    def __init__(self, amplitude=70.0, freq=0.25):
        super().__init__(); self.A = amplitude; self.w = 2 * math.pi * freq
    def value(self):
        return self.A * math.sin(self.w * max(0.0, self.t - 0.2))

class RefRandom(Reference):
    def __init__(self, num_terms=5, amp_range=(30.0, 120.0), freq_range=(0.08, 0.5), seed_val=0):
        super().__init__(); self.num_terms=num_terms; self.amp_range=amp_range; self.freq_range=freq_range
        self._rng = random.Random(seed_val); self.seed_val = seed_val
        self.A=[]; self.w=[]; self.phi=[]; self.reset()
    def set_seed(self, seed_val:int):
        self.seed_val=int(seed_val); self._rng=random.Random(self.seed_val); self.reset()
    def reset(self):
        super().reset()
        self.A = [self._rng.uniform(*self.amp_range) for _ in range(self.num_terms)]
        freqs = [self._rng.uniform(*self.freq_range) for _ in range(self.num_terms)]
        self.w = [2*math.pi*f for f in freqs]
        self.phi = [self._rng.uniform(0, 2*math.pi) for _ in range(self.num_terms)]
    def value(self):
        t = max(0.0, self.t - 0.2)
        return sum(self.A[i]*math.sin(self.w[i]*t + self.phi[i]) for i in range(self.num_terms))

# -----------------------------
# Plants y(t)
# -----------------------------
class PlantFirstOrder:
    """y' = (-y + k u)/τ   ->   G(s)=k/(τ s + 1)"""
    def __init__(self, k=1.0, tau=0.50):
        self.k=k; self.tau=tau; self.y=0.0
    def reset(self): self.y=0.0
    def step(self, u, dt):
        self.y += ((-self.y + self.k*u)/max(self.tau,1e-9))*dt
        return self.y

class PlantSecondOrder:
    """y'' + 2ζωn y' + ωn² y = k u   ->   G(s)=k/(s² + 2ζωn s + ωn²)"""
    def __init__(self, k=1.0, wn=2.5, zeta=0.6):
        self.k=k; self.wn=wn; self.zeta=zeta; self.y=0.0; self.v=0.0
    def reset(self): self.y=0.0; self.v=0.0
    def step(self, u, dt):
        a = self.k*u - 2*self.zeta*self.wn*self.v - (self.wn**2)*self.y
        self.v += a*dt; self.y += self.v*dt
        return self.y

# -----------------------------
# Controllers u = f(e)
# -----------------------------
class ControllerP:
    def __init__(self, Kp=1.6, Kff=0.0): self.Kp=Kp; self.Kff=Kff
    def reset(self): pass
    def step(self, e, dt, r=0.0): return self.Kff*r + self.Kp*e

class ControllerPD:
    def __init__(self, Kp=2.4, Kd=0.10, alpha=0.25):
        self.Kp=Kp; self.Kd=Kd; self.alpha=alpha; self.prev_e=0.0; self.d_hat=0.0
    def reset(self): self.prev_e=0.0; self.d_hat=0.0
    def step(self, e, dt, r=0.0):
        raw = (e - self.prev_e)/dt if dt>0 else 0.0
        self.d_hat = (1-self.alpha)*self.d_hat + self.alpha*raw
        self.prev_e = e
        return self.Kp*e + self.Kd*self.d_hat

class ControllerPID:
    # tuned for FO k=1, τ=0.5 → fast, well-damped, zero SSE
    def __init__(self, Kp=1.4, Ki=2.0, Kd=0.08, u_min=-800.0, u_max=800.0, alpha=0.25):
        self.Kp=Kp; self.Ki=Ki; self.Kd=Kd
        self.u_min=u_min; self.u_max=u_max; self.alpha=alpha
        self.integral=0.0; self.prev_e=0.0; self.d_hat=0.0
    def reset(self):
        self.integral=0.0; self.prev_e=0.0; self.d_hat=0.0
    def step(self, e, dt, r=0.0):
        raw = (e - self.prev_e)/dt if dt>0 else 0.0
        self.d_hat = (1-self.alpha)*self.d_hat + self.alpha*raw
        self.integral += e*dt
        u = self.Kp*e + self.Ki*self.integral + self.Kd*self.d_hat
        if u>self.u_max:
            self.integral -= (u-self.u_max)/max(self.Ki,1e-9)*0.5; u=self.u_max
        elif u<self.u_min:
            self.integral -= (u-self.u_min)/max(self.Ki,1e-9)*0.5; u=self.u_min
        self.prev_e = e
        return u

# -----------------------------
# Custom transfer function controller via SymPy (with fallback)
# -----------------------------
try:
    import sympy as sp
    SYMPY_OK = True
except Exception:
    SYMPY_OK = False

class ControllerCustomTF:
    """Realises C(s) in controllable canonical form. Falls back to PID if SymPy missing."""
    def __init__(self, expr_str="(1.8*s + 3.0)/(s + 2.0)", scale: float = 1.0, pid_fallback=None):
        self.expr_str = expr_str
        self.scale = scale
        self.pid_fallback = pid_fallback  # ControllerPID instance
        self.A = None; self.B = None; self.C = None; self.D = 0.0
        self.x = []; self.err_msg = None
        self.build_from_string(expr_str)
    def reset(self):
        if self.A is None and self.pid_fallback: self.pid_fallback.reset()
        self.x = [0.0]*(len(self.A) if self.A is not None else 0)
    def build_from_string(self, s_expr: str):
        self.err_msg = None
        if not SYMPY_OK:
            self.A=self.B=self.C=None; self.D=0.0; self.x=[]; self.err_msg="SymPy not available"
            return
        try:
            s = sp.symbols('s')
            expr = sp.simplify(sp.together(sp.sympify(s_expr, locals={'s': s})))
            num, den = sp.fraction(expr)
            num = sp.Poly(num, s); den = sp.Poly(den, s)
            q, r = sp.div(num, den)
            # Only allow constant direct term; otherwise, force user to give a proper TF
            if q.as_expr() == 0:
                d_term = 0.0
            elif q.as_expr().free_symbols:
                self.err_msg = "Controller must be proper (deg(num) < deg(den)). Try dividing by (s) or adding a pole."
                self.A = self.B = self.C = None; self.D = 0.0; self.x = []
                return
            else:
                d_term = float(q.as_expr())
            num = sp.Poly(r, s)
            n = int(den.degree())

            if n <= 0:
                self.A=self.B=self.C=None
                self.D = d_term + (float(num.all_coeffs()[0]) / float(den.all_coeffs()[0]) if den.all_coeffs()[0]!=0 else 0.0)
                self.x=[]
                return
            den_coeffs = [float(c) for c in den.all_coeffs()]
            lead = den_coeffs[0]
            den_coeffs = [c/lead for c in den_coeffs]
            num_coeffs = [float(c)/lead for c in (num.all_coeffs() if num.degree()>=0 else [0.0])]
            if len(num_coeffs) < n: num_coeffs = [0.0]*(n-len(num_coeffs)) + num_coeffs
            elif len(num_coeffs) > n: num_coeffs = num_coeffs[-n:]
            a = den_coeffs[1:]
            A = [[0.0]*n for _ in range(n)]
            for i in range(n-1): A[i][i+1]=1.0
            A[-1] = [-ai for ai in a]
            B = [0.0]*n; B[-1]=1.0
            C = num_coeffs[:]; D = d_term
            self.A=A; self.B=B; self.C=C; self.D=D; self.x=[0.0]*n
        except Exception as ex:
            self.err_msg = f"Parse error: {ex}"
            self.A=self.B=self.C=None; self.D=0.0; self.x=[]
    def step(self, e, dt, r=0.0):
        if self.A is None:
            # fallback behaviour (PID)
            if self.pid_fallback:
                return self.pid_fallback.step(e, dt, r)
            return self.scale*(self.D*e)
        n = len(self.x)
        xdot = [0.0]*n
        for i in range(n):
            acc = 0.0; Ai = self.A[i]
            for j in range(n): acc += Ai[j]*self.x[j]
            acc += self.B[i]*e; xdot[i]=acc
        for i in range(n): self.x[i] += xdot[i]*dt
        u = sum(self.C[i]*self.x[i] for i in range(n)) + self.D*e
        return self.scale*u

# -----------------------------
# Non-idealities
# -----------------------------
class Effects:
    def __init__(self):
        self.enable_dist=False; self.enable_noise=False; self.enable_lag=False; self.enable_hyst=False; self.enable_sat=False
        self.dist_amp=60.0; self.dist_freq=0.25
        self.noise_std=2.0; self.lag_tau=0.06
        self.hyst_width=6.0; self.sat_min=-900.0; self.sat_max=900.0
        self._u_lag=0.0
    def disturbance(self,t): return 0.0 if not self.enable_dist else self.dist_amp*math.sin(2*math.pi*self.dist_freq*t)
    def measure(self,y): return y if not self.enable_noise else y + random.gauss(0.0,self.noise_std)
    def _hysteresis(self,u):
        if not self.enable_hyst: return u
        if abs(u)<=self.hyst_width: return 0.0
        return u - self.hyst_width*math.copysign(1.0,u)
    def _lag(self,u,dt):
        if not self.enable_lag: return u
        tau=max(self.lag_tau,1e-6); self._u_lag += (u-self._u_lag)*(dt/tau); return self._u_lag
    def _saturate(self,u): return u if not self.enable_sat else max(self.sat_min, min(self.sat_max,u))
    def apply_actuator_chain(self,u_cmd,dt):
        u=self._hysteresis(u_cmd); u=self._lag(u,dt); u=self._saturate(u); return u

# -----------------------------
# Simulation core
# -----------------------------
from enum import Enum
class PlantMode(Enum): FIRST=1; SECOND=2
class CtrlMode(Enum): P=1; PD=2; PID=3; CUSTOM=4

class Simulation:
    def __init__(self):
        self.plant_mode=PlantMode.FIRST
        self.ctrl_mode=CtrlMode.PID
        self.ref_name="STEP"
        self.first_order  = PlantFirstOrder(k=1.0, tau=0.50)
        self.second_order = PlantSecondOrder(k=1.0, wn=2.5, zeta=0.6)
        self.ctrl_p   = ControllerP(Kp=1.6, Kff=0.0)
        self.ctrl_pd  = ControllerPD(Kp=2.4, Kd=0.10)
        self.ctrl_pid = ControllerPID(Kp=1.4, Ki=2.0, Kd=0.08, u_min=-800, u_max=800)
        self.ctrl_custom = ControllerCustomTF("(1.8*s + 3.0)/(s + 2.0)", pid_fallback=self.ctrl_pid)
        self.fx=Effects()
        self.refs={"IMPULSE":RefImpulse(90.0,0.05),"STEP":RefStep(80.0),"RAMP":RefRamp(80.0),
                   "QUAD":RefQuadratic(90.0),"SINE":RefSine(70.0,0.25),
                   "COMPETE":RefRandom(num_terms=5, amp_range=(30.0,120.0), freq_range=(0.08,0.5), seed_val=0)}
        self.random_seed=0; self.t=0.0; self.reset()
    def reset(self):
        self.first_order.reset(); self.second_order.reset()
        self.ctrl_p.reset(); self.ctrl_pd.reset(); self.ctrl_pid.reset(); self.ctrl_custom.reset()
        for r in self.refs.values(): r.reset()
        self.refs["COMPETE"].set_seed(self.random_seed)
        self.t=0.0; self.fx._u_lag=0.0
    def select_plant(self,pm): self.plant_mode=pm; self.reset()
    def select_ctrl(self,cm): self.ctrl_mode=cm; self.reset()
    def select_ref(self,name): self.ref_name=name; self.reset()
    def step(self,dt):
        self.t+=dt; ref=self.refs[self.ref_name]; ref.step(dt); r=ref.value()
        y_true=self.first_order.y if self.plant_mode==PlantMode.FIRST else self.second_order.y
        y_meas=self.fx.measure(y_true); e=r - y_meas
        if   self.ctrl_mode==CtrlMode.P:   u_cmd=self.ctrl_p.step(e,dt,r)
        elif self.ctrl_mode==CtrlMode.PD:  u_cmd=self.ctrl_pd.step(e,dt,r)
        elif self.ctrl_mode==CtrlMode.PID: u_cmd=self.ctrl_pid.step(e,dt,r)
        else:                              u_cmd=self.ctrl_custom.step(e,dt,r)
        u_act=self.fx.apply_actuator_chain(u_cmd,dt); u_in=u_act + self.fx.disturbance(self.t)
        y = self.first_order.step(u_in,dt) if self.plant_mode==PlantMode.FIRST else self.second_order.step(u_in,dt)
        return r,y,e,u_act

# -----------------------------
# Parameter modals (commit on Close/Apply)
# -----------------------------
@dataclass
class ParamField:
    name: str; getter: callable; setter: callable; fmt: str
    rect_label: pygame.Rect=None; input: TextInput=None
    def layout(self,x,y,w):
        self.rect_label=pygame.Rect(x,y,w-190,28)
        self.input=TextInput(pygame.Rect(x+w-178,y,160,28)); self.input.set_float(self.getter(), self.fmt)
    def draw(self,surf):
        surf.blit(FONT.render(self.name,True,COLOR_TEXT),(self.rect_label.x,self.rect_label.y+6)); self.input.draw(surf)
    def handle(self,event):
        before=self.input.text; handled=self.input.handle_event(event)
        if (before!=self.input.text and not self.input.focus) or (handled and not self.input.focus):
            val=self.input.get_float(self.getter()); self.setter(val); self.input.set_float(self.getter(), self.fmt); return True
        return handled
    def commit(self):
        val=self.input.get_float(self.getter()); self.setter(val); self.input.set_float(self.getter(), self.fmt)

class PlantParamsModal:
    def __init__(self):
        self.visible=False; self.rect=pygame.Rect(160,110,WIDTH-320,HEIGHT-220)
        self.fields=[]; self.btn_close=Button(pygame.Rect(self.rect.right-100,self.rect.top+16,80,28),"Close")
        self.btn_reset=Button(pygame.Rect(self.rect.left+16,self.rect.top+16,110,28),"Reset")
        self.title="Plant Parameters — G(s)"
    def build(self,sim):
        self.fields.clear()
        if sim.plant_mode==PlantMode.FIRST:
            self.fields+=[ParamField("k (gain)",lambda:sim.first_order.k, lambda v:setattr(sim.first_order,"k",v), "{:.3f}"),
                          ParamField("tau (s)",lambda:sim.first_order.tau,lambda v:setattr(sim.first_order,"tau",v),"{:.3f}")]
        else:
            self.fields+=[ParamField("k (gain)",lambda:sim.second_order.k, lambda v:setattr(sim.second_order,"k",v), "{:.3f}"),
                          ParamField("wn (rad/s)",lambda:sim.second_order.wn,lambda v:setattr(sim.second_order,"wn",v),"{:.3f}"),
                          ParamField("zeta (-)",lambda:sim.second_order.zeta,lambda v:setattr(sim.second_order,"zeta",v),"{:.3f}")]
        y=self.rect.top+62
        for pf in self.fields: pf.layout(self.rect.left+20,y,self.rect.width-40); y+=40
    def open(self,sim): self.visible=True; self.build(sim)
    def close(self): self.visible=False
    def draw(self,surf,sim):
        if not self.visible: return
        overlay=pygame.Surface((WIDTH,HEIGHT),pygame.SRCALPHA); overlay.fill((0,0,0,150)); surf.blit(overlay,(0,0))
        rect=self.rect; pygame.draw.rect(surf,(28,30,34),rect, border_radius=14); pygame.draw.rect(surf,(70,72,78),rect,2, border_radius=14)
        surf.blit(BIG.render(self.title,True,COLOR_TEXT),(rect.left+20,rect.top+18))
        self.btn_close.draw(surf); self.btn_reset.draw(surf)
        for pf in self.fields: pf.draw(surf)
    def handle(self,event,sim):
        if not self.visible: return False
        handled=False
        for pf in self.fields: handled = pf.handle(event) or handled

        # NEW: click outside the modal commits and closes
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and not self.rect.collidepoint(event.pos):
            for pf in self.fields: pf.commit()
            sim.reset()
            self.close()
            return True

        if self.btn_close.handle(event):
            for pf in self.fields: pf.commit()
            sim.reset()
            self.close()
            return True



        if self.btn_reset.handle(event):
            if sim.plant_mode==PlantMode.FIRST: sim.first_order.k=1.0; sim.first_order.tau=0.50
            else: sim.second_order.k=1.0; sim.second_order.wn=2.5; sim.second_order.zeta=0.6
            self.build(sim); return True
        return handled

class CtrlParamsModal:
    def __init__(self, ctrl_custom: ControllerCustomTF):
        self.visible=False; self.rect=pygame.Rect(160,110,WIDTH-320,HEIGHT-220)
        self.fields=[]; self.btn_close=Button(pygame.Rect(self.rect.right-100,self.rect.top+16,80,28),"Close")
        self.btn_reset=Button(pygame.Rect(self.rect.left+16,self.rect.top+16,110,28),"Reset")
        self.btn_apply=Button(pygame.Rect(self.rect.right-200,self.rect.top+16,90,28),"Apply")
        self.title="Controller Parameters — C(s)"
        self.ctrl_custom=ctrl_custom
        self.expr_input=TextInput(pygame.Rect(self.rect.left+20,self.rect.top+70,self.rect.width-40,28), self.ctrl_custom.expr_str)
        self.mode_cached=CtrlMode.PID
    def build(self,sim):
        self.fields.clear(); self.mode_cached=sim.ctrl_mode
        if sim.ctrl_mode==CtrlMode.P:
            self.fields+=[ParamField("Kp",lambda:sim.ctrl_p.Kp,lambda v:setattr(sim.ctrl_p,"Kp",v),"{:.3f}"),
                          ParamField("Kff",lambda:sim.ctrl_p.Kff,lambda v:setattr(sim.ctrl_p,"Kff",v),"{:.3f}")]
        elif sim.ctrl_mode==CtrlMode.PD:
            self.fields+=[ParamField("Kp",lambda:sim.ctrl_pd.Kp,lambda v:setattr(sim.ctrl_pd,"Kp",v),"{:.3f}"),
                          ParamField("Kd",lambda:sim.ctrl_pd.Kd,lambda v:setattr(sim.ctrl_pd,"Kd",v),"{:.4f}")]
        elif sim.ctrl_mode==CtrlMode.PID:
            self.fields+=[ParamField("Kp",lambda:sim.ctrl_pid.Kp,lambda v:setattr(sim.ctrl_pid,"Kp",v),"{:.3f}"),
                          ParamField("Ki",lambda:sim.ctrl_pid.Ki,lambda v:setattr(sim.ctrl_pid,"Ki",v),"{:.3f}"),
                          ParamField("Kd",lambda:sim.ctrl_pid.Kd,lambda v:setattr(sim.ctrl_pid,"Kd",v),"{:.3f}"),
                          ParamField("u_min",lambda:sim.ctrl_pid.u_min,lambda v:setattr(sim.ctrl_pid,"u_min",v),"{:.1f}"),
                          ParamField("u_max",lambda:sim.ctrl_pid.u_max,lambda v:setattr(sim.ctrl_pid,"u_max",v),"{:.1f}")]
        y=self.rect.top+62
        for pf in self.fields: pf.layout(self.rect.left+20,y,self.rect.width-40); y+=40
        if self.mode_cached==CtrlMode.CUSTOM:
            self.expr_input.rect=pygame.Rect(self.rect.left+20,y+10,self.rect.width-40,28)
    def open(self,sim): self.visible=True; self.build(sim)
    def close(self): self.visible=False
    def _commit_fields(self): 
        for pf in self.fields: pf.commit()
    def _apply_expr(self):
        txt=self.expr_input.text.strip()
        if txt:
            self.ctrl_custom.build_from_string(txt)
            if not self.ctrl_custom.err_msg:
                self.ctrl_custom.expr_str=txt; self.ctrl_custom.reset()
    def draw(self,surf,sim):
        if not self.visible: return
        overlay=pygame.Surface((WIDTH,HEIGHT),pygame.SRCALPHA); overlay.fill((0,0,0,150)); surf.blit(overlay,(0,0))
        rect=self.rect; pygame.draw.rect(surf,(28,30,34),rect, border_radius=14); pygame.draw.rect(surf,(70,72,78),rect,2, border_radius=14)
        surf.blit(BIG.render(self.title,True,COLOR_TEXT),(rect.left+20,rect.top+18))
        self.btn_close.draw(surf); self.btn_reset.draw(surf); self.btn_apply.draw(surf)
        for pf in self.fields: pf.draw(surf)
        if self.mode_cached==CtrlMode.CUSTOM:
            lab=FONT.render("C(s) =",True,COLOR_TEXT); surf.blit(lab,(self.expr_input.rect.x,self.expr_input.rect.y-20))
            self.expr_input.draw(surf)
            info=FONT.render("Example: (1.8*s + 3.0)/(s + 2.0)",True,COLOR_SUB); surf.blit(info,(self.expr_input.rect.x,self.expr_input.rect.bottom+8))
            if not SYMPY_OK:
                err=FONT.render("SymPy not available — using PID fallback",True,(255,120,120)); surf.blit(err,(self.expr_input.rect.x,self.expr_input.rect.bottom+28))
            elif self.ctrl_custom.err_msg:
                err=FONT.render(self.ctrl_custom.err_msg,True,(255,120,120)); surf.blit(err,(self.expr_input.rect.x,self.expr_input.rect.bottom+28))
            else:
                ok=FONT.render("Parsed OK",True,(120,200,140)); surf.blit(ok,(self.expr_input.rect.x,self.expr_input.rect.bottom+28))
    def handle(self,event,sim):
        if not self.visible: return False
        handled=False
        for pf in self.fields: handled = pf.handle(event) or handled
        used = self.expr_input.handle_event(event) if self.mode_cached==CtrlMode.CUSTOM else False
        handled = handled or used
        if self.btn_apply.handle(event):
            self._commit_fields()
            if self.mode_cached==CtrlMode.CUSTOM: self._apply_expr()
            sim.reset()
            return True

        if self.btn_close.handle(event):
            self._commit_fields()
            if self.mode_cached==CtrlMode.CUSTOM: self._apply_expr()
            sim.reset()
            self.close()
            return True


        if self.btn_reset.handle(event):
            if self.mode_cached==CtrlMode.P:
                sim.ctrl_p.Kp=1.6; sim.ctrl_p.Kff=0.0
            elif self.mode_cached==CtrlMode.PD:
                sim.ctrl_pd.Kp=2.4; sim.ctrl_pd.Kd=0.10; sim.ctrl_pd.reset()
            elif self.mode_cached==CtrlMode.PID:
                sim.ctrl_pid.Kp=1.4; sim.ctrl_pid.Ki=2.0; sim.ctrl_pid.Kd=0.08
                sim.ctrl_pid.u_min=-800.0; sim.ctrl_pid.u_max=800.0; sim.ctrl_pid.reset()
                sim.reset()
            elif self.mode_cached==CtrlMode.CUSTOM:
                self.expr_input.text="(1.8*s + 3.0)/(s + 2.0)"; self._apply_expr()
            self.build(sim); return True
        return handled

# -----------------------------
# Results/Competition
# -----------------------------
class CompetitionManager:
    def __init__(self, sim, duration=10.0):
        self.sim=sim; self.duration=duration; self.active=False; self.finished=False
        self.block=False; self.elapsed=0.0; self.score_iae=0.0; self._just_finished=False
    def start(self):
        self.active=True; self.finished=False; self.block=False
        self.elapsed=0.0; self.score_iae=0.0
        if self.sim.ref_name!="COMPETE": self.sim.select_ref("COMPETE")
        else: self.sim.reset()
    def reset(self):
        self.active=False; self.finished=False; self.block=False
        self.elapsed=0.0; self.score_iae=0.0; self._just_finished=False
    def update(self,dt,abs_e):
        if not self.active or self.finished: return
        self.elapsed+=dt; self.score_iae+=abs_e*dt
        if self.elapsed>=self.duration:
            self.finished=True; self.block=True; self.active=False; self._just_finished=True
    def consume_just_finished(self):
        jf=self._just_finished; self._just_finished=False; return jf

class ResultsModal:
    def __init__(self, competition:'CompetitionManager'):
        self.visible=False; self.rect=pygame.Rect(220,150,WIDTH-440,HEIGHT-300)
        self.comp=competition; self.btn_close=Button(pygame.Rect(self.rect.centerx-60,self.rect.bottom-56,120,40),"Close")
        self.title="Competition Results"; self.score=0.0
    def open(self): self.visible=True; self.score=self.comp.score_iae
    def close(self): self.visible=False
    def draw(self,surf):
        if not self.visible: return
        backdrop=pygame.Surface((WIDTH,HEIGHT)); backdrop.fill((16,18,20)); surf.blit(backdrop,(0,0))
        pygame.draw.rect(surf,(28,30,34),self.rect, border_radius=14); pygame.draw.rect(surf,(70,72,78),self.rect,2, border_radius=14)
        surf.blit(BIG.render(self.title,True,COLOR_TEXT),(self.rect.centerx-90,self.rect.top+16))
        score_txt=BIG.render(f"Your score (IAE over 10s): {self.score:.2f}",True,COLOR_OK)
        surf.blit(score_txt,(self.rect.centerx - score_txt.get_width()//2, self.rect.top+70))
        self.btn_close.draw(surf)
    def handle(self,event):
        if not self.visible: return False
        if self.btn_close.handle(event): self.close(); return True
        return False

# -----------------------------
# Frequency response utilities
# -----------------------------
def plant_tf(sim: 'Simulation'):
    if sim.plant_mode==PlantMode.FIRST:
        numG=[sim.first_order.k]; denG=[sim.first_order.tau, 1.0]
    else:
        # matches ODE used in sim: y''+2ζωn y'+ωn² y = k u
        numG=[sim.second_order.k]; denG=[1.0, 2*sim.second_order.zeta*sim.second_order.wn, sim.second_order.wn**2]
    return np.array(numG,float), np.array(denG,float)

def controller_tf(sim: 'Simulation'):
    if sim.ctrl_mode==CtrlMode.P:   numH,denH=[sim.ctrl_p.Kp],[1.0]
    elif sim.ctrl_mode==CtrlMode.PD: numH,denH=[sim.ctrl_pd.Kd, sim.ctrl_pd.Kp],[1.0]
    elif sim.ctrl_mode==CtrlMode.PID: numH,denH=[sim.ctrl_pid.Kd, sim.ctrl_pid.Kp, sim.ctrl_pid.Ki],[1.0,0.0]
    else:
        if SYMPY_OK:
            try:
                s=sp.symbols('s'); expr=sp.sympify(sim.ctrl_custom.expr_str, locals={'s':s})
                num,den=sp.fraction(sp.together(expr))
                numH=[float(c) for c in sp.Poly(num,s).all_coeffs()]
                denH=[float(c) for c in sp.Poly(den,s).all_coeffs()]
            except Exception:
                numH,denH=[1.0],[1.0]
        else:
            # fallback: use the current PID's TF
            numH=[sim.ctrl_pid.Kd, sim.ctrl_pid.Kp, sim.ctrl_pid.Ki]; denH=[1.0,0.0]
    return np.array(numH,float), np.array(denH,float)

def compute_open_loop(sim: 'Simulation', w=None):
    numG,denG = plant_tf(sim); numH,denH = controller_tf(sim)
    numL=np.polymul(numG,numH); denL=np.polymul(denG,denH)
    sysL=signal.TransferFunction(numL,denL)
    poles=np.roots(denL)
    if w is None: w=np.logspace(-2,2,600)
    w,mag,phase=signal.bode(sysL,w=w)
    _,H=signal.freqresp(sysL,w)
    gm_db,gm_lin,wpc,pm_deg,wgc = compute_margins(w,mag,phase)
    return dict(w=w,mag=mag,phase=phase,H=H,poles=poles,gm_db=gm_db,gm_lin=gm_lin,wpc=wpc,pm_deg=pm_deg,wgc=wgc)

def compute_margins(w, mag_db, phase_deg):
    """Return (GM_dB, GM_lin, w_pc, PM_deg, w_gc). None if not found."""
    lw = np.log10(w)

    def lerp(a, b, t):  # linear interpolation helper
        return a + t * (b - a)

    # ---- Gain crossover (|L| = 0 dB) -> Phase margin ----
    wgc = None
    pm = None
    for i in range(len(mag_db) - 1):
        m0, m1 = mag_db[i], mag_db[i + 1]
        if (m0 >= 0 and m1 <= 0) or (m0 <= 0 and m1 >= 0):
            t = (0.0 - m0) / (m1 - m0 + 1e-12)         # interpolate in the segment
            lwgc = lerp(lw[i], lw[i + 1], t)           # log10(ω_g)
            wgc = 10 ** lwgc                           # ω_g
            ph = lerp(phase_deg[i], phase_deg[i + 1], t)  # phase at ω_g
            pm = 180.0 + ph                            # phase margin (deg)
            break

    # ---- Phase crossover (∠L = -180°) -> Gain margin ----
    wpc = None
    gm_db = None
    gm_lin = None
    for i in range(len(phase_deg) - 1):
        p0, p1 = phase_deg[i], phase_deg[i + 1]
        if (p0 + 180.0 >= 0 and p1 + 180.0 <= 0) or (p0 + 180.0 <= 0 and p1 + 180.0 >= 0):
            t = (-180.0 - p0) / (p1 - p0 + 1e-12)
            lwpc = lerp(lw[i], lw[i + 1], t)           # log10(ω_p)
            wpc = 10 ** lwpc                           # ω_p
            m = lerp(mag_db[i], mag_db[i + 1], t)      # mag (dB) at ω_p
            gm_db = -m                                  # gain margin in dB
            gm_lin = 10 ** (gm_db / 20.0)              # linear GM
            break

    return gm_db, gm_lin, wpc, pm, wgc


# -----------------------------
# Drawing helpers / plots
# -----------------------------
def _draw_box(surface, rect, bg=(28,30,34), border=(70,72,78)):
    pygame.draw.rect(surface, bg, rect, border_radius=10)
    pygame.draw.rect(surface, border, rect, width=2, border_radius=10)

def _polyline(surface, pts, color):
    if len(pts)>=2: pygame.draw.lines(surface, color, False, pts, 2)

def _map_to_rect(xn, yn, rect):
    return (rect.x + int(xn * rect.w), rect.y + int((1-yn) * rect.h))

def draw_nyquist(surface, rect, H, poles):
    prev_clip=surface.get_clip(); surface.set_clip(rect); _draw_box(surface, rect)
    inner=rect.inflate(-16,-32); inner.y+=10
    xr=np.real(H); yi=np.imag(H)
    xs=np.concatenate([xr, np.array([-1.0])]); ys=np.concatenate([yi, np.array([0.0])])
    if poles.size>0: xs=np.concatenate([xs,np.real(poles)]); ys=np.concatenate([ys,np.imag(poles)])
    xmin,xmax=np.min(xs),np.max(xs); ymin,ymax=np.min(ys),np.max(ys)
    cx,cy=0.5*(xmax+xmin),0.5*(ymax+ymin); half=0.5*max(xmax-xmin,ymax-ymin); half=max(half,1e-3)*1.25
    xmin,xmax = cx-half, cx+half; ymin,ymax = cy-half, cy+half
    def norm_xy(x,y):
        xn=(x-xmin)/(xmax-xmin); yn=(y-ymin)/(ymax-ymin); return _map_to_rect(xn,yn,inner)
    if xmin<0<xmax: pygame.draw.line(surface,(60,60,66),norm_xy(0,ymin),norm_xy(0,ymax),1)
    if ymin<0<ymax: pygame.draw.line(surface,(60,60,66),norm_xy(xmin,0),norm_xy(xmax,0),1)
    pts=[norm_xy(x,y) for x,y in zip(xr,yi)]; ptsm=[norm_xy(x,-y) for x,y in zip(xr,yi)]
    _polyline(surface, pts, COLOR_ACCENT); _polyline(surface, ptsm, (150,150,150))
    pygame.draw.circle(surface,(255,100,100),norm_xy(-1,0),4)
    for p in poles:
        px,py=norm_xy(np.real(p),np.imag(p))
        pygame.draw.line(surface,(255,200,100),(px-6,py-6),(px+6,py+6),2)
        pygame.draw.line(surface,(255,200,100),(px-6,py+6),(px+6,py-6),2)
    title=SMALL.render("Nyquist of L(jω) where L(s)=C(s)G(s)  [jω ≈ j·w]",True,COLOR_TEXT)
    surface.blit(title,(rect.x+8,rect.y+6))
    surface.set_clip(prev_clip)

def draw_bode(surface, rect_mag, rect_phase, w, mag, phase):
    prev_clip=surface.get_clip()
    surface.set_clip(rect_mag); _draw_box(surface, rect_mag); inner_m=rect_mag.inflate(-16,-16)
    surface.set_clip(rect_phase); _draw_box(surface, rect_phase); inner_p=rect_phase.inflate(-16,-16)
    mmin,mmax=np.min(mag),np.max(mag); 
    if mmax-mmin<1e-6: mmin,mmax=mmin-1,mmax+1
    pmin,pmax=np.min(phase),np.max(phase);
    if pmax-pmin<1e-6: pmin,pmax=pmin-10,pmax+10
    lw=np.log10(w); lw0,lw1=lw[0],lw[-1]
    def pts(rect,y):
        out=[]; 
        for wi,yi in zip(w,y):
            xn=(np.log10(wi)-lw0)/(lw1-lw0); out.append(_map_to_rect(xn, yi, rect))
        return out
    ymag=(mag-mmin)/(mmax-mmin); yphase=(phase-pmin)/(pmax-pmin)
    surface.set_clip(rect_mag); _polyline(surface, pts(inner_m, ymag), COLOR_ACCENT)
    surface.blit(SMALL.render("Bode magnitude of L(jω): 20log10|L(jω)| (dB)  [ω=w]",True,COLOR_TEXT),(rect_mag.x+10,rect_mag.y+10))
    surface.set_clip(rect_phase); _polyline(surface, pts(inner_p, yphase), COLOR_ACCENT)
    surface.blit(SMALL.render("Bode phase of L(jω): ∠L(jω) (deg)",True,COLOR_TEXT),(rect_phase.x+10,rect_phase.y+10))
    surface.set_clip(prev_clip)

# -----------------------------
# UI rows (Plant, Controller, Reference)
# -----------------------------
def layout_row_buttons(x0, y, labels, right_buttons=(), min_w=140, gap=10):
    buttons=[]; x=x0
    for lbl in labels:
        w=max(min_w, FONT.size(lbl)[0]+36); buttons.append(Button(pygame.Rect(x,y,w,40),lbl)); x+=w+gap
    right=[]; rx=WIDTH-12
    for rlbl,rw in reversed(right_buttons):
        rx-=rw; right.append(Button(pygame.Rect(rx,y,rw,40),rlbl)); rx-=gap
    right.reverse(); return buttons, right

# -----------------------------
# Assemble and run
# -----------------------------
sim = Simulation()

# Row 1: Plant G(s) — shift buttons to the right of the title
TITLE_SPACE = 180  # leave space so text never overlaps first button
plant_labels = ["G: First-Order", "G: Second-Order"]
plant_buttons, plant_right = layout_row_buttons(TITLE_SPACE, 8, plant_labels, right_buttons=[("Plant Params", 150)])
btn_plant_params = plant_right[0]; plant_buttons[0].active=True

# Row 2: Controller C(s)
ctrl_labels = ["C: P", "C: PD", "C: PID", "C: Custom C(s)"]
ctrl_buttons, ctrl_right = layout_row_buttons(TITLE_SPACE, 8 + ROW_H + ROW_GAP, ctrl_labels,
                                              right_buttons=[("C Params / Custom", 190)])
btn_ctrl_params = ctrl_right[0]; ctrl_buttons[2].active=True  # PID default

# Row 3: Plot header
row3_y = 8 + 2*ROW_H + 2*ROW_GAP
plot_header_rect = pygame.Rect(0, row3_y, WIDTH, ROW_H)

# Bottom row: Reference r(t) + seed
ref_labels = ["IMPULSE", "STEP", "RAMP", "QUAD", "SINE", "COMPETE"]
ref_buttons = [Button(pygame.Rect(16 + i*140, HEIGHT - BOTBAR_H + 14, 130, 36), label)
               for i, label in enumerate(ref_labels)]
ref_buttons[1].active = True  # STEP default

# Seed input for COMPETE
seed_label_rect = pygame.Rect(ref_buttons[-1].rect.right + 12, HEIGHT - BOTBAR_H + 14, 80, 20)
seed_input = TextInput(pygame.Rect(seed_label_rect.right + 6, HEIGHT - BOTBAR_H + 10, 100, 28), "0")
btn_seed_apply = Button(pygame.Rect(seed_input.rect.right + 8, HEIGHT - BOTBAR_H + 10, 90, 28), "Set Seed")

# Effects toggles
effect_specs = [("Disturb", "enable_dist"),
                ("Noise",   "enable_noise"),
                ("Lag",     "enable_lag"),
                ("Hyst",    "enable_hyst"),
                ("Sat",     "enable_sat")]
effect_toggles = []
for i, (lab, _) in enumerate(effect_specs):
    y = TOGGLE_START_Y + i * (TOGGLE_H + TOGGLE_GAP)
    effect_toggles.append(Toggle(pygame.Rect(TOGGLE_COL_X, y, TOGGLE_W, TOGGLE_H), lab, False))

# Modals
plant_modal = PlantParamsModal()
ctrl_modal  = CtrlParamsModal(sim.ctrl_custom)

# Competition/results
competition = CompetitionManager(sim)
results_modal = ResultsModal(competition)

# Plot cache
plot_cache = dict(data=None, next_t=0.0, sig=None)

def plot_signature(sim: Simulation):
    # describe L(s)=C(s)G(s) to decide when to recompute
    numG, denG = plant_tf(sim)
    numC, denC = controller_tf(sim)
    return ("L", tuple(numG.tolist()), tuple(denG.tolist()),
                 tuple(numC.tolist()), tuple(denC.tolist()),
                 sim.ctrl_mode.value, sim.plant_mode.value)

# Time history
history = []   # (t, r, y)
HORIZON_SEC = 10.0

# -----------------------------
# Main loop
# -----------------------------
running = True
while running:
    dt = clock.tick(120) / 1000.0

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            sim.reset(); history.clear(); competition.reset()

        # Handle modals first
        if results_modal.visible and results_modal.handle(event):
            continue
        if plant_modal.visible and plant_modal.handle(event, sim):
            history.clear()
            plot_cache["next_t"] = 0.0
            continue
        if ctrl_modal.visible and ctrl_modal.handle(event, sim):
            history.clear()
            plot_cache["next_t"] = 0.0
            continue

        # Row 1: Plant buttons
        for i, b in enumerate(plant_buttons):
            if b.handle(event):
                for bb in plant_buttons: bb.active = False
                b.active = True
                sim.select_plant(PlantMode.FIRST if i == 0 else PlantMode.SECOND)
                history.clear(); competition.reset()
                plot_cache["next_t"] = 0.0
        if btn_plant_params.handle(event):
            plant_modal.open(sim)

        # Row 2: Controller buttons
        for i, b in enumerate(ctrl_buttons):
            if b.handle(event):
                for bb in ctrl_buttons: bb.active = False
                b.active = True
                sim.select_ctrl([CtrlMode.P, CtrlMode.PD, CtrlMode.PID, CtrlMode.CUSTOM][i])
                history.clear(); competition.reset()
                ctrl_modal.build(sim)
                plot_cache["next_t"] = 0.0
        if btn_ctrl_params.handle(event):
            ctrl_modal.open(sim)

        # Bottom row: reference buttons + seed
        for i, btn in enumerate(ref_buttons):
            if btn.handle(event):
                for bb in ref_buttons: bb.active = False
                btn.active = True
                name = ref_labels[i]
                sim.select_ref(name)
                history.clear()
                if name == "COMPETE":
                    competition.start()
                else:
                    competition.reset()
        seed_input.handle_event(event)
        if btn_seed_apply.handle(event):
            sim.random_seed = int(seed_input.get_float(0))
            sim.refs["COMPETE"].set_seed(sim.random_seed)
            if sim.ref_name == "COMPETE":
                sim.reset()
                competition.start()

        # Effects toggles
        for i, tgl in enumerate(effect_toggles):
            if tgl.handle(event):
                attr = effect_specs[i][1]
                setattr(sim.fx, attr, tgl.active)

    # Simulation step & scoring
    if not competition.block:
        r, y, e, u = sim.step(dt)
        if competition.active:
            competition.update(dt, abs(e))
            if competition.consume_just_finished():
                results_modal.open()
        # update time history (keep recent window)
        history.append((sim.t, r, y))
        t_cut = sim.t - HORIZON_SEC
        while history and history[0][0] < t_cut:
            history.pop(0)

    # Refresh plots (~4 Hz or when params changed)
    sig_now = plot_signature(sim)
    if (plot_cache["data"] is None) or (sim.t >= plot_cache["next_t"]) or (sig_now != plot_cache["sig"]):
        plot_cache["data"] = compute_open_loop(sim)
        plot_cache["sig"] = sig_now
        plot_cache["next_t"] = sim.t + 0.25

    # -------- drawing --------
    screen.fill(COLOR_BG)

    # Row 1: Plant row with G notation (title left, buttons start at TITLE_SPACE)
    pygame.draw.rect(screen, COLOR_PANEL, (0, 0, WIDTH, ROW_H))
    title_g = BIG.render("Plant  G(s)", True, COLOR_TEXT)
    screen.blit(title_g, (12, 8))
    for b in plant_buttons: b.draw(screen)
    btn_plant_params.draw(screen)

    # Row 2: Controller row with C notation
    y_row2 = 8 + ROW_H + ROW_GAP
    pygame.draw.rect(screen, COLOR_PANEL, (0, y_row2-8, WIDTH, ROW_H))
    title_c = BIG.render("Controller  C(s)", True, COLOR_TEXT)
    screen.blit(title_c, (12, y_row2))
    for b in ctrl_buttons: b.draw(screen)
    btn_ctrl_params.draw(screen)

    # Row 3: Plot header banner with explicit notation
    pygame.draw.rect(screen, COLOR_PANEL, plot_header_rect)
    header_txt = BIG.render("Plots: Nyquist & Bode of  L(jω) = C(jω) G(jω)", True, COLOR_TEXT)
    screen.blit(header_txt, (12, plot_header_rect.y + 10))

    # Left column: Nyquist + Bode + margins (no overlap)
    pygame.draw.rect(screen, COLOR_BG, LEFT_AREA)
    gap = 10
    metrics_h = 64
    nyq_h  = int(LEFT_AREA.h * 0.44)

    # Bode boxes take whatever vertical space remains ABOVE the pinned metrics panel
    metrics_rect = pygame.Rect(LEFT_AREA.x + 8,
                            LEFT_AREA.bottom - metrics_h - 8,   # PINNED at bottom
                            LEFT_AREA.w - 16,
                            metrics_h)

    avail_for_bode = (metrics_rect.top - LEFT_AREA.y) - nyq_h - 2*gap
    bode_h = max(110, avail_for_bode // 2)

    rect_nyq  = pygame.Rect(LEFT_AREA.x, LEFT_AREA.y, LEFT_AREA.w, nyq_h)
    rect_bmag = pygame.Rect(LEFT_AREA.x, rect_nyq.bottom + gap, LEFT_AREA.w, bode_h)
    rect_bph  = pygame.Rect(LEFT_AREA.x, rect_bmag.bottom + gap, LEFT_AREA.w, bode_h)




    if plot_cache["data"] is not None:
        d = plot_cache["data"]
        draw_nyquist(screen, rect_nyq, d["H"], d["poles"])
        draw_bode(screen, rect_bmag, rect_bph, d["w"], d["mag"], d["phase"])
    else:
        d = {"gm_db": None, "gm_lin": None, "wpc": None, "pm_deg": None, "wgc": None}

    # Margins box
    pygame.draw.rect(screen, (28, 30, 34), metrics_rect, border_radius=10)
    pygame.draw.rect(screen, (70, 72, 78), metrics_rect, width=2, border_radius=10)
    title = SMALL.render("Gain & Phase Margins (from L)", True, COLOR_TEXT)
    screen.blit(title, (metrics_rect.x + 10, metrics_rect.y + 6))

    gm_db  = d.get("gm_db"); gm_lin = d.get("gm_lin"); wpc   = d.get("wpc")
    pm_deg = d.get("pm_deg"); wgc    = d.get("wgc")

    def fmt(v, alt="—"):
        return alt if v is None else v

    text1 = f"GM: {fmt(None if gm_db is None else f'{gm_db:.1f} dB')} (×{fmt(None if gm_lin is None else f'{gm_lin:.2f}')}) @ ωp={fmt(None if wpc is None else f'{wpc:.2g}')}"
    text2 = f"PM: {fmt(None if pm_deg is None else f'{pm_deg:.1f}°')}          @ ωg={fmt(None if wgc is None else f'{wgc:.2g}')}"
    screen.blit(SMALL.render(text1, True, COLOR_TEXT), (metrics_rect.x + 10, metrics_rect.y + 30))
    screen.blit(SMALL.render(text2, True, COLOR_TEXT), (metrics_rect.x + 10, metrics_rect.y + 52))

    # Right column — Time response (top) + Simulation view (bottom)
    resp_h = 260
    resp_rect = pygame.Rect(SIM_AREA.x + 12, SIM_AREA.y + 12, SIM_AREA.w - 24, resp_h)

    def draw_time_response(surface, rect, history, text_color=COLOR_TEXT):
        _draw_box(surface, rect)
        title = SMALL.render("Time Response — r(t) vs y(t)  (Closed-loop)", True, text_color)
        surface.blit(title, (rect.x + 8, rect.y + 6))
        if len(history) < 2: return
        inner = rect.inflate(-16, -28); inner.y += 6
        t_vals = [h[0] for h in history]
        r_vals = [h[1] for h in history]
        y_vals = [h[2] for h in history]
        t_min, t_max = min(t_vals), max(t_vals)
        if t_max - t_min < 1e-9: return
        y_min = min(min(r_vals), min(y_vals))
        y_max = max(max(r_vals), max(y_vals))
        if abs(y_max - y_min) < 1e-9:
            pad = 1.0; y_min -= pad; y_max += pad
        else:
            pad = 0.08 * (y_max - y_min); y_min -= pad; y_max += pad
        for i in range(1, 6):
            x = inner.x + int(inner.w * i / 6)
            pygame.draw.line(surface, (60, 60, 66), (x, inner.y), (x, inner.bottom), 1)
        for i in range(1, 4):
            y = inner.y + int(inner.h * i / 4)
            pygame.draw.line(surface, (60, 60, 66), (inner.x, y), (inner.right, y), 1)
        def to_xy(t, yv):
            xn = (t - t_min) / (t_max - t_min)
            yn = (yv - y_min) / (y_max - y_min)
            return _map_to_rect(xn, yn, inner)
        pts_r = [to_xy(t, r) for t, r in zip(t_vals, r_vals)]
        pts_y = [to_xy(t, y) for t, y in zip(t_vals, y_vals)]
        _polyline(surface, pts_r, COLOR_ACCENT)
        _polyline(surface, pts_y, (255, 100, 100))
        rng_lbl = SMALL.render(f"y∈[{y_min:.1f}, {y_max:.1f}]", True, COLOR_SUB)
        surface.blit(rng_lbl, (rect.right - rng_lbl.get_width() - 8, rect.y + 6))
        lx, ly = rect.x + 10, rect.bottom - 20
        pygame.draw.line(surface, COLOR_ACCENT, (lx, ly), (lx + 18, ly), 2)
        surface.blit(SMALL.render("r(t)", True, COLOR_TEXT), (lx + 24, ly - 7))
        pygame.draw.line(surface, (255, 100, 100), (lx + 70, ly), (lx + 88, ly), 2)
        surface.blit(SMALL.render("y(t)", True, COLOR_TEXT), (lx + 94, ly - 7))

    draw_time_response(screen, resp_rect, history)

    # Simulation view
    sim_vis_rect = pygame.Rect(SIM_AREA.x + 12, resp_rect.bottom + 10, SIM_AREA.w - 24, SIM_AREA.bottom - (resp_rect.bottom + 10))
    _draw_box(screen, sim_vis_rect, bg=(24,26,30))
    pygame.draw.line(screen, (60, 60, 66), (sim_vis_rect.left,  sim_vis_rect.centery), (sim_vis_rect.right, sim_vis_rect.centery), 1)
    pygame.draw.line(screen, (60, 60, 66), (sim_vis_rect.centerx, sim_vis_rect.top),  (sim_vis_rect.centerx, sim_vis_rect.bottom), 1)
    screen.blit(SMALL.render("Simulation View — Output vs Reference (x-axis position)", True, COLOR_TEXT),
                (sim_vis_rect.x + 8, sim_vis_rect.y + 6))

    # Retrieve last values
    try:
        rr, yy, ee, uu = (r, y, e, u)
    except NameError:
        rr, yy, ee, uu = (0.0, 0.0, 0.0, 0.0)

    x_ref = int(sim_vis_rect.centerx + rr)
    x_out = int(sim_vis_rect.centerx + yy)

    pygame.draw.circle(screen, COLOR_OK, (x_ref, sim_vis_rect.centery), 10)
    pygame.draw.circle(screen, COLOR_ACCENT, (x_out, sim_vis_rect.centery), 10)
    pygame.draw.line(screen, COLOR_WARN, (x_out, sim_vis_rect.centery - 30), (x_ref, sim_vis_rect.centery - 30), 3)

    # Countdown during COMPETE
    if competition.active:
        seconds_left = max(0.0, competition.duration - competition.elapsed)
        ct = GIANT.render(f"{int(math.ceil(seconds_left))}", True, (255, 255, 100))
        screen.blit(ct, (sim_vis_rect.centerx - ct.get_width()//2, sim_vis_rect.top + 24))

    # Compact info panel (right)
    panel_rect = pygame.Rect(SIM_AREA.right - PANEL_W, SIM_AREA.top + 12, PANEL_W - 12, PANEL_H)
    pygame.draw.rect(screen, (28, 30, 34), panel_rect, border_radius=12)
    pygame.draw.rect(screen, (70, 72, 78), panel_rect, width=2, border_radius=12)

    plant_str = "G: 1st-order" if sim.plant_mode == PlantMode.FIRST else "G: 2nd-order"
    ctrl_str = {CtrlMode.P:"C: P", CtrlMode.PD:"C: PD", CtrlMode.PID:"C: PID", CtrlMode.CUSTOM:"C: Custom"}[sim.ctrl_mode]
    info_lines = [
        plant_str + "    " + ctrl_str,
        f"Ref: {sim.ref_name}",
        f"t = {sim.t:5.2f} s",
        f"e = {ee:7.2f}",
        f"u = {uu:7.2f}",
    ]
    for i, L in enumerate(info_lines):
        color = COLOR_TEXT if i < 2 else COLOR_SUB
        text = FONT.render(L, True, color)
        screen.blit(text, (panel_rect.x + 12, panel_rect.y + 10 + i*20))

    # Effects list
    for t in effect_toggles:
        t.draw(screen)

    # Bottom bar: references + seed
    pygame.draw.rect(screen, COLOR_PANEL, (0, HEIGHT - BOTBAR_H, WIDTH, BOTBAR_H))
    for b in ref_buttons: b.draw(screen)
    # seed widgets
    lab = SMALL.render("seed:", True, COLOR_TEXT)
    screen.blit(lab, (seed_label_rect.x, seed_label_rect.y + 8))
    seed_input.draw(screen)
    btn_seed_apply.draw(screen)

    # Modals last
    plant_modal.draw(screen, sim)
    ctrl_modal.draw(screen, sim)
    results_modal.draw(screen)

    pygame.display.flip()

pygame.quit()
