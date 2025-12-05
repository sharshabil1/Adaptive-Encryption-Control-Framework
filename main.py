import tkinter as tk
from tkinter import ttk
from tkinter import filedialog
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# --- 1. Simulation Logic (Backend) ---
class Agent:
    def __init__(self, id, x, y, desired_x, desired_y):
        self.id = id
        self.pos = np.array([x, y], dtype=float)
        self.vel = np.array([0.0, 0.0], dtype=float)
        self.desired_pos = np.array([desired_x, desired_y], dtype=float)
        self.encryption = 'AES'
        self.threat_level = 0.0
        self.delay_factor = 1.0

class Simulation:
    def __init__(self):
        self.N = 4
        self.dt = 0.05
        self.t = 0
        self.k1 = 2.0
        self.k2 = 3.0
        self.params = {'threat_level': 0.3, 'bandwidth': 1.0, 'agent_spacing': 1.0}
        self.history = {'time': [], 'error': []}
        self.current_scores = [0, 0, 0, 0]
        self.L = np.array([[1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 1, -1], [-1, 0, 0, 1]])
        self.agents = []
        self.initialize_agents()

    def initialize_agents(self):
        self.agents = []
        self.t = 0
        self.history = {'time': [], 'error': []}
        self.current_scores = [0, 0, 0, 0]
        r = self.params['agent_spacing']
        angles = [math.pi/4, 3*math.pi/4, 5*math.pi/4, 7*math.pi/4]
        for i in range(self.N):
            des_x = r * math.cos(angles[i])
            des_y = r * math.sin(angles[i])
            start_x = (np.random.rand() - 0.5) * 3
            start_y = (np.random.rand() - 0.5) * 3
            a = Agent(i, start_x, start_y, des_x, des_y)
            a.vel = (np.random.rand(2) - 0.5) * 0.5
            self.agents.append(a)

    def update(self):
        self.t += self.dt
        r = self.params['agent_spacing']
        angles = [math.pi/4, 3*math.pi/4, 5*math.pi/4, 7*math.pi/4]
        total_error = 0
        # 1. Decision Logic
        for i, agent in enumerate(self.agents):
            agent.desired_pos = np.array([r * math.cos(angles[i]), r * math.sin(angles[i])])
            neighbors = [self.agents[j] for j in range(self.N) if self.L[i][j] < 0]
            avg_dist = np.mean([np.linalg.norm(agent.pos - n.pos) for n in neighbors]) if neighbors else 1.0
            threat_var = math.sin(self.t * 0.3 + agent.id) * 0.1
            local_threat = max(0.0, min(1.0, self.params['threat_level'] + threat_var))
            form_error = np.linalg.norm(agent.pos - agent.desired_pos)
            # Scoring
            score = (local_threat * 40)
            if avg_dist > r * 1.5: score += 20
            elif avg_dist > r * 1.2: score += 10
            if form_error > 0.5: score += 15
            score -= (1 - self.params['bandwidth']) * 25
            self.current_scores[i] = max(0, score) 
            # Selection
            if score >= 50: enc, delay = 'RSA', 50
            elif score >= 25 or (self.params['bandwidth'] < 0.5 and local_threat > 0.4): enc, delay = 'DES', 15
            else: enc, delay = 'AES', 5
            if self.params['bandwidth'] < 0.3: enc, delay = 'AES', 5
            agent.encryption = enc
            agent.delay_factor = 1.0 / (1.0 + delay / 100.0)
        # 2. Physics Update
        for i, agent in enumerate(self.agents):
            err = agent.pos - agent.desired_pos
            total_error += np.linalg.norm(err)
            consensus = np.zeros(2)
            for j in range(self.N):
                if self.L[i][j] != 0:
                    neighbor = self.agents[j]
                    offset = agent.desired_pos - neighbor.desired_pos
                    consensus += self.L[i][j] * ((agent.pos - neighbor.pos) - offset)
            u = agent.delay_factor * (-self.k1 * err - self.k2 * agent.vel - consensus)
            agent.vel = agent.vel * 0.98 + u * self.dt
            agent.pos += agent.vel * self.dt
        # Record History
        self.history['time'].append(self.t)
        self.history['error'].append(total_error / self.N)

# --- 2. The GUI (Frontend) ---
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Adaptive Encryption Control - Dashboard")
        self.root.geometry("1200x800") 
        self.root.configure(bg="#f0f2f5") 

        self.sim = Simulation()
        self.running = False
        self.frame_count = 0 
        self.scale = 80
        self.center_x = 350 
        self.center_y = 300

        self.setup_ui()
        self.setup_graphs() 
        self.draw_loop()

    def setup_ui(self):
        # Left Frame: Canvas
        left_frame = tk.Frame(self.root, bg="#0f172a")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Right Frame: Controls & Graphs
        right_frame = tk.Frame(self.root, bg="white", width=450)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)

        # --- Left Side Header (Title + Zoom) ---
        header_frame = tk.Frame(left_frame, bg="#0f172a")
        header_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(header_frame, text="Tactical View", bg="#0f172a", fg="white", font=("Arial", 14, "bold")).pack(side=tk.LEFT)
        
        # Zoom Buttons
        zoom_frame = tk.Frame(header_frame, bg="#0f172a")
        zoom_frame.pack(side=tk.RIGHT)
        
        btn_zoom_out = tk.Button(zoom_frame, text=" - ", font=("Arial", 12, "bold"), bg="#1e293b", fg="white", 
                                 relief="flat", width=3, command=lambda: self.change_zoom(0.8))
        btn_zoom_out.pack(side=tk.LEFT, padx=2)
        
        tk.Label(zoom_frame, text="Zoom", bg="#0f172a", fg="#94a3b8").pack(side=tk.LEFT, padx=5)
        
        btn_zoom_in = tk.Button(zoom_frame, text=" + ", font=("Arial", 12, "bold"), bg="#1e293b", fg="white", 
                                relief="flat", width=3, command=lambda: self.change_zoom(1.2))
        btn_zoom_in.pack(side=tk.LEFT, padx=2)

        # Canvas
        self.canvas = tk.Canvas(left_frame, bg="#1e293b", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # --- Right Side: Controls ---
        controls_frame = tk.Frame(right_frame, bg="white", padx=15, pady=15)
        controls_frame.pack(fill=tk.X)

        tk.Label(controls_frame, text="Control Parameters", bg="white", fg="#333", font=("Arial", 12, "bold")).pack(anchor="w", pady=(0, 10))

        # Helper to create slider with value label
        def create_slider(parent, label_text, key, min_v, max_v, init_v):
            # Container for Label + Value
            lbl_frame = tk.Frame(parent, bg="white")
            lbl_frame.pack(fill=tk.X)
            
            lbl = tk.Label(lbl_frame, text=f"{label_text}: {init_v:.2f}", bg="white", fg="#555", font=("Arial", 9))
            lbl.pack(side=tk.LEFT)
            
            # Update function
            def on_slide(val):
                v = float(val)
                self.update_param(key, v)
                lbl.config(text=f"{label_text}: {v:.2f}")

            var = tk.DoubleVar(value=init_v)
            ttk.Scale(parent, from_=min_v, to=max_v, variable=var, 
                      command=on_slide).pack(fill=tk.X, pady=(0, 12))
            return var

        self.threat_var = create_slider(controls_frame, "Threat Level", 'threat_level', 0.0, 1.0, 0.3)
        self.bw_var = create_slider(controls_frame, "Bandwidth", 'bandwidth', 0.1, 1.0, 1.0)
        self.space_var = create_slider(controls_frame, "Agent Spacing", 'agent_spacing', 0.5, 2.0, 1.0)

        # --- Buttons ---
        btn_frame = tk.Frame(controls_frame, bg="white")
        btn_frame.pack(fill=tk.X, pady=5)
        
        btn_style = {"relief": "flat", "padx": 5, "pady": 4, "font": ("Arial", 9)}
        
        self.btn_start = tk.Button(btn_frame, text="Start", bg="#2563eb", fg="white", command=self.toggle_sim, **btn_style)
        self.btn_start.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        
        tk.Button(btn_frame, text="Reset", bg="#64748b", fg="white", command=self.reset_sim, **btn_style).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 2))

        tk.Button(btn_frame, text="💾 Save Graphs", bg="#0f172a", fg="white", command=self.save_graphs, **btn_style).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        # --- Right Side: Graphs Container ---
        self.graph_frame = tk.Frame(right_frame, bg="white")
        self.graph_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    def change_zoom(self, factor):
        self.scale *= factor
        # Optional: Clamp zoom levels so it doesn't get too crazy
        self.scale = max(20, min(300, self.scale))
        self.draw_frame() # Redraw immediately

    def save_graphs(self):
        was_running = self.running
        if self.running:
            self.toggle_sim()

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("PDF Document", "*.pdf")],
            title="Save Graphs snapshot"
        )

        if file_path:
            try:
                self.fig.savefig(file_path, dpi=150, bbox_inches='tight')
                print(f"Successfully saved graphs to: {file_path}")
            except Exception as e:
                print(f"Error saving file: {e}")

        if was_running and not self.running:
            self.toggle_sim()

    def setup_graphs(self):
        self.fig = Figure(figsize=(4, 7), dpi=100, facecolor="white")
        self.fig.subplots_adjust(hspace=0.5, top=0.95, bottom=0.05, left=0.15, right=0.95)
        self.c_rsa = '#ef4444'
        self.c_des = '#f59e0b'
        self.c_aes = '#10b981'

        # Graph 1
        self.ax1 = self.fig.add_subplot(311)
        self.ax1.set_title("Current Encryption", fontsize=10, fontweight='bold')
        self.ax1.set_ylabel("Encryption Type")
        self.ax1.set_ylim(0, 3)
        self.ax1.set_yticks([0.5, 1.5, 2.5])
        self.ax1.set_yticklabels(['AES', 'DES', 'RSA'])
        self.ax1.set_xticks([1, 2, 3, 4])
        self.ax1.grid(True, alpha=0.3)
        self.bars1 = self.ax1.bar([1, 2, 3, 4], [0,0,0,0], color='gray', width=0.5)

        # Graph 2
        self.ax2 = self.fig.add_subplot(312)
        self.ax2.set_title("Encryption Decision Scores", fontsize=10, fontweight='bold')
        self.ax2.set_ylabel("Decision Score")
        self.ax2.set_ylim(0, 100)
        self.ax2.set_xticks([1, 2, 3, 4])
        self.ax2.grid(True, alpha=0.3)
        self.ax2.axhline(50, color=self.c_rsa, linestyle='--', alpha=0.5, linewidth=1, label='RSA (≥50)')
        self.ax2.axhline(25, color=self.c_des, linestyle='--', alpha=0.5, linewidth=1, label='DES (25-49)')
        self.ax2.legend(loc='upper right', fontsize=6)
        self.bars2 = self.ax2.bar([1, 2, 3, 4], [0,0,0,0], color='gray', width=0.5)

        # Graph 3
        self.ax3 = self.fig.add_subplot(313)
        self.ax3.set_title("Formation Error Over Time", fontsize=10, fontweight='bold')
        self.ax3.set_ylabel("Error (m)")
        self.ax3.set_xlabel("Time (s)")
        self.ax3.grid(True, alpha=0.3)
        self.line_error, = self.ax3.plot([], [], 'b-', linewidth=2)

        self.canvas_fig = FigureCanvasTkAgg(self.fig, master=self.graph_frame)
        self.canvas_fig.draw()
        self.canvas_fig.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def update_param(self, key, val):
        self.sim.params[key] = val

    def toggle_sim(self):
        self.running = not self.running
        self.btn_start.config(text="Pause" if self.running else "Resume")
        if self.running:
            self.draw_loop()

    def reset_sim(self):
        self.running = False
        self.sim.initialize_agents()
        self.btn_start.config(text="Start")
        for bar in self.bars1: bar.set_height(0)
        for bar in self.bars2: bar.set_height(0)
        self.line_error.set_data([], [])
        self.canvas_fig.draw()
        self.draw_frame()

    def update_graphs(self):
        if not self.sim.history['time']: return
        type_map = {'AES': 0.5, 'DES': 1.5, 'RSA': 2.5}
        color_map = {'AES': self.c_aes, 'DES': self.c_des, 'RSA': self.c_rsa}
        
        for i, agent in enumerate(self.sim.agents):
            enc_type = agent.encryption
            self.bars1[i].set_height(type_map[enc_type])
            self.bars1[i].set_color(color_map[enc_type])
        
        scores = self.sim.current_scores
        for i, score in enumerate(scores):
            self.bars2[i].set_height(score)
            if score >= 50: c = self.c_rsa
            elif score >= 25: c = self.c_des
            else: c = self.c_aes
            self.bars2[i].set_color(c)
        
        t = self.sim.history['time']
        err = self.sim.history['error']
        self.line_error.set_data(t, err)
        if t:
            self.ax3.set_xlim(max(0, t[-1] - 15), max(15, t[-1]))
            self.ax3.set_ylim(0, max(2.0, max(err)*1.1))
        self.canvas_fig.draw()

    def to_screen(self, x, y):
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        cx = w / 2 if w > 1 else self.center_x
        cy = h / 2 if h > 1 else self.center_y
        return cx + x * self.scale, cy - y * self.scale

    def draw_frame(self):
        self.canvas.delete("all")
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        self.canvas.create_rectangle(0,0,w,h, fill="#1e293b", outline="")
        cx = w / 2 if w > 1 else self.center_x
        cy = h / 2 if h > 1 else self.center_y
        
        # Desired formation
        des_coords = []
        for a in self.sim.agents:
            sx, sy = self.to_screen(a.desired_pos[0], a.desired_pos[1])
            des_coords.extend([sx, sy])
        if len(des_coords) > 0:
            self.canvas.create_polygon(des_coords, outline="#3b82f6", fill="", dash=(4, 4), width=1)
        
        # Links
        for i in range(self.sim.N):
            sx1, sy1 = self.to_screen(self.sim.agents[i].pos[0], self.sim.agents[i].pos[1])
            j = (i + 1) % self.sim.N
            sx2, sy2 = self.to_screen(self.sim.agents[j].pos[0], self.sim.agents[j].pos[1])
            self.canvas.create_line(sx1, sy1, sx2, sy2, fill="#64748b", width=1)
        
        # Agents
        colors = {'AES': '#10b981', 'DES': '#f59e0b', 'RSA': '#ef4444'}
        for a in self.sim.agents:
            sx, sy = self.to_screen(a.pos[0], a.pos[1])
            c = colors[a.encryption]
            self.canvas.create_oval(sx-18, sy-18, sx+18, sy+18, fill=c, stipple="gray25", outline="")
            self.canvas.create_oval(sx-12, sy-12, sx+12, sy+12, fill=c, outline="white", width=2)
            self.canvas.create_text(sx, sy, text=str(a.id+1), fill="white", font=("Arial", 9, "bold"))

    def draw_loop(self):
        if self.running:
            self.sim.update()
            self.draw_frame()
            if self.frame_count % 5 == 0:
                self.update_graphs()
            self.frame_count += 1
            self.root.after(30, self.draw_loop)

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
