import tkinter as tk
from tkinter import ttk, filedialog, font
import cv2
from PIL import Image, ImageTk
import threading
from ultralytics import YOLO
import glob

# --- CONFIGURACIÓN ---
CLASS_ID_MOTO = 3

class YoloApp:
    def __init__(self, root_window):
        self.root = root_window
        self.root.title("Contador de Motos (YOLO) - Interfaz Dinámica")
        self.root.geometry("1200x950")

        # --- Estado de la aplicación ---
        self.is_running = False
        self.video_thread = None
        self.video_path = None
        self.cap = None

        # --- Estado del Modelo ---
        self.model = None
        self.loaded_model_path = ""

        # --- Variables de Conteo ---
        self.motorcycle_count = 0
        self.zone_x1, self.zone_y1, self.zone_x2, self.zone_y2 = 0, 0, 0, 0
        self.track_positions = {}
        
        # --- Variables de Previsualización ---
        self.preview_frame = None
        self.preview_photo = None

        # --- Configurar Estilo ---
        self.style = ttk.Style(self.root)
        self.style.theme_use('clam')
        self.default_font = font.nametofont("TkDefaultFont")
        self.default_font.configure(family="Helvetica", size=10)
        self.root.option_add("*Font", self.default_font)
        self.style.configure('TButton', padding=6, relief="flat", background="#e1e1e1")
        self.style.map('TButton',
            foreground=[('disabled', '#a1a1a1'), ('active', 'black')],
            background=[('disabled', '#f0f0f0'), ('active', '#d1d1d1')]
        )
        self.style.configure('Stats.TLabel', font=("Helvetica", 16, "bold"), padding=10)

        # --- Configurar la UI ---
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(expand=True, fill=tk.BOTH)

        # 3. Frame de Configuración (Sliders) - Se va al fondo
        config_frame = ttk.Labelframe(main_frame, text="Configuración de Detección", padding=10)
        config_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=5)

        # Selector de Modelo
        model_frame = ttk.Frame(config_frame)
        model_frame.pack(fill=tk.X, pady=5)
        ttk.Label(model_frame, text="Seleccionar Modelo:").pack(side=tk.LEFT, padx=5)
        model_files = glob.glob("*.pt")
        if not model_files: model_files = ["No se encontraron modelos .pt"]
        self.model_combo = ttk.Combobox(model_frame, values=model_files, state="readonly")
        self.model_combo.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=5)
        if "yolo11s.pt" in model_files: self.model_combo.set("yolo11s.pt")
        elif model_files: self.model_combo.current(0)

        # Sliders para la Zona
        zone_frame = ttk.Frame(config_frame)
        zone_frame.pack(fill=tk.X, pady=5)
        
        pos_frame = ttk.Frame(zone_frame)
        pos_frame.pack(fill=tk.X, expand=True, side=tk.LEFT, padx=5)
        ttk.Label(pos_frame, text="Centro X (%)").pack()
        self.center_x_slider = ttk.Scale(pos_frame, from_=0, to=100, orient=tk.HORIZONTAL, command=self.on_slider_change)
        self.center_x_slider.set(50)
        self.center_x_slider.pack(fill=tk.X)
        
        ttk.Label(pos_frame, text="Centro Y (%)").pack()
        self.center_y_slider = ttk.Scale(pos_frame, from_=0, to=100, orient=tk.HORIZONTAL, command=self.on_slider_change)
        self.center_y_slider.set(50)
        self.center_y_slider.pack(fill=tk.X)

        size_frame = ttk.Frame(zone_frame)
        size_frame.pack(fill=tk.X, expand=True, side=tk.LEFT, padx=5)
        ttk.Label(size_frame, text="Ancho (%)").pack()
        self.width_slider = ttk.Scale(size_frame, from_=1, to=100, orient=tk.HORIZONTAL, command=self.on_slider_change)
        self.width_slider.set(20)
        self.width_slider.pack(fill=tk.X)
        
        ttk.Label(size_frame, text="Alto (%)").pack()
        self.height_slider = ttk.Scale(size_frame, from_=1, to=100, orient=tk.HORIZONTAL, command=self.on_slider_change)
        self.height_slider.set(100)
        self.height_slider.pack(fill=tk.X)

        # 2. Frame de Controles Principales (Botones y Stats)
        controls_frame = ttk.Frame(main_frame)
        controls_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=5)
        
        self.btn_load = ttk.Button(controls_frame, text="Cargar Video", command=self.load_video)
        self.btn_load.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.btn_start = ttk.Button(controls_frame, text="Iniciar Conteo", command=self.start_processing, state=tk.DISABLED)
        self.btn_start.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.btn_stop = ttk.Button(controls_frame, text="Detener", command=self.stop_processing, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.stats_label = ttk.Label(controls_frame, text="Motos contadas: 0", style='Stats.TLabel')
        self.stats_label.pack(side=tk.RIGHT, padx=20)
        
        # 1. Frame Superior (Video)
        video_frame = ttk.Frame(main_frame, relief=tk.SUNKEN, borderwidth=2)
        video_frame.pack(expand=True, fill=tk.BOTH, pady=5)
        
        self.video_label = tk.Label(video_frame, text="Carga un video para comenzar", bg="black")
        self.video_label.pack(expand=True, fill=tk.BOTH)
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def on_slider_change(self, value):
        self.update_preview_canvas()

    def _calculate_zone_coordinates(self, w, h):
        center_x_r = self.center_x_slider.get() / 100.0
        center_y_r = self.center_y_slider.get() / 100.0
        width_r = self.width_slider.get() / 100.0
        height_r = self.height_slider.get() / 100.0
        
        cx = int(w * center_x_r)
        cy = int(h * center_y_r)
        half_w = int(w * width_r / 2)
        half_h = int(h * height_r / 2)
        
        x1 = cx - half_w
        x2 = cx + half_w
        y1 = cy - half_h
        y2 = cy + half_h
        return x1, y1, x2, y2

    def update_preview_canvas(self):
        if self.is_running or self.preview_frame is None:
            return

        try:
            h, w, _ = self.preview_frame.shape
            x1, y1, x2, y2 = self._calculate_zone_coordinates(w, h)
            
            frame_with_preview = self.preview_frame.copy()
            overlay = frame_with_preview.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), -1)
            frame_with_preview = cv2.addWeighted(overlay, 0.3, frame_with_preview, 0.7, 0)
            cv2.rectangle(frame_with_preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            img_rgb = cv2.cvtColor(frame_with_preview, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(img_rgb)
            
            target_w = self.video_label.winfo_width()
            target_h = self.video_label.winfo_height()
            pil_image = self.resize_image(pil_image, (target_w, target_h))
            
            self.preview_photo = ImageTk.PhotoImage(image=pil_image)
            self.video_label.config(image=self.preview_photo)
            self.video_label.image = self.preview_photo
        
        except Exception as e:
            print(f"Error al actualizar preview: {e}")

    def load_video(self):
        file_path = filedialog.askopenfilename(filetypes=(("Archivos MP4", "*.mp4"), ("Todos los archivos", "*.*")))
        if file_path:
            self.video_path = file_path
            self.btn_start.config(state=tk.NORMAL)
            
            cap_preview = cv2.VideoCapture(self.video_path)
            ret, frame = cap_preview.read()
            if ret:
                self.preview_frame = frame
                self.root.after(100, self.update_preview_canvas) 
            else:
                self.preview_frame = None
                self.video_label.config(text="Error al cargar el video")
            cap_preview.release()

    def start_processing(self):
        if self.is_running or not self.video_path:
            return

        try:
            selected_path = self.model_combo.get()
            if not selected_path or not selected_path.endswith(".pt"):
                self.video_label.config(text="Error: Selecciona un modelo .pt válido")
                return
            
            if self.loaded_model_path != selected_path:
                print(f"Cargando nuevo modelo: {selected_path}")
                self.model = YOLO(selected_path)
                self.loaded_model_path = selected_path
            else:
                print(f"Usando modelo ya cargado: {self.loaded_model_path}")
                
            self.cap = cv2.VideoCapture(self.video_path)
            if not self.cap.isOpened():
                raise IOError("No se puede abrir el video.")

            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.zone_x1, self.zone_y1, self.zone_x2, self.zone_y2 = self._calculate_zone_coordinates(w, h)
            
            self.is_running = True
            self.btn_load.config(state=tk.DISABLED)
            self.btn_start.config(state=tk.DISABLED)
            self.btn_stop.config(state=tk.NORMAL)
            self.model_combo.config(state=tk.DISABLED)
            self.center_x_slider.config(state=tk.DISABLED)
            self.center_y_slider.config(state=tk.DISABLED)
            self.width_slider.config(state=tk.DISABLED)
            self.height_slider.config(state=tk.DISABLED)

            self.motorcycle_count = 0
            self.track_positions = {}

            self.video_thread = threading.Thread(target=self.video_loop)
            self.video_thread.daemon = True
            self.video_thread.start()
        
        except Exception as e:
            print(f"Error al iniciar: {e}")
            self.stop_processing()

    def stop_processing(self):
        self.is_running = False
        
        self.btn_load.config(state=tk.NORMAL)
        self.btn_start.config(state=tk.NORMAL if self.video_path else tk.DISABLED)
        self.btn_stop.config(state=tk.DISABLED)
        self.model_combo.config(state=tk.NORMAL)
        self.center_x_slider.config(state=tk.NORMAL)
        self.center_y_slider.config(state=tk.NORMAL)
        self.width_slider.config(state=tk.NORMAL)
        self.height_slider.config(state=tk.NORMAL)
        
        if self.video_thread and self.video_thread.is_alive():
            self.video_thread.join(timeout=1.0)
            
        if self.cap:
            self.cap.release()
        
        # -----------------------------------------------------------------
        # LÍNEA CORREGIDA
        # -----------------------------------------------------------------
        # En lugar de poner "0", mostramos el conteo final.
        self.stats_label.config(text=f"Motos contadas: {self.motorcycle_count}")
        # -----------------------------------------------------------------

        if self.preview_frame is not None:
             self.root.after(100, self.update_preview_canvas)
        else:
             self.video_label.config(image=None, text="Procesamiento detenido.", bg="black")

    def video_loop(self):
        try:
            while self.is_running:
                ret, frame = self.cap.read()
                if not ret:
                    print("Fin del video.")
                    break

                results_generator = self.model.track(
                    source=frame, 
                    persist=True, 
                    classes=[CLASS_ID_MOTO],
                    verbose=False
                )
                
                if not results_generator: continue
                
                results = results_generator[0]
                frame_with_boxes = results.plot()
                
                if results.boxes.id is not None:
                    boxes = results.boxes.cpu().numpy()
                    
                    for box in boxes:
                        track_id = int(box.id[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cx = (x1 + x2) // 2
                        cy = (y1 + y2) // 2
                        
                        current_pos = "inside" if (self.zone_x1 < cx < self.zone_x2) and \
                                                  (self.zone_y1 < cy < self.zone_y2) else "outside"
                        
                        last_pos = self.track_positions.get(track_id, "outside")

                        if last_pos == "outside" and current_pos == "inside":
                            self.motorcycle_count += 1
                        
                        self.track_positions[track_id] = current_pos

                
                overlay = frame_with_boxes.copy()
                cv2.rectangle(overlay, (self.zone_x1, self.zone_y1), (self.zone_x2, self.zone_y2), (0, 255, 0), -1)
                frame_with_boxes = cv2.addWeighted(overlay, 0.3, frame_with_boxes, 0.7, 0)
                cv2.rectangle(frame_with_boxes, (self.zone_x1, self.zone_y1), (self.zone_x2, self.zone_y2), (0, 255, 0), 2)
                
                cv2.putText(
                    frame_with_boxes, 
                    f'Motos: {self.motorcycle_count}', 
                    (50, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    2, (0, 0, 255), 3
                )
                
                img_rgb = cv2.cvtColor(frame_with_boxes, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(img_rgb)
                
                target_w = self.video_label.winfo_width()
                target_h = self.video_label.winfo_height()
                pil_image = self.resize_image(pil_image, (target_w, target_h))
                
                self.photo = ImageTk.PhotoImage(image=pil_image)

                self.root.after(0, self.update_gui)

        except Exception as e:
            print(f"Error en el bucle de video: {e}")
        
        finally:
            print("Video finalizado o detenido.")
            self.root.after(0, self.stop_processing)

    def update_gui(self):
        if self.is_running and hasattr(self, 'photo'):
            self.video_label.config(image=self.photo)
            self.video_label.image = self.photo 
        
        self.stats_label.config(text=f"Motos contadas: {self.motorcycle_count}")

    def resize_image(self, img, target_size):
        target_w, target_h = target_size
        if target_w < 10 or target_h < 10: target_w, target_h = 800, 600
        original_w, original_h = img.size
        ratio_w = target_w / original_w
        ratio_h = target_h / original_h
        ratio = min(ratio_w, ratio_h)
        if ratio <= 0: ratio = 1
        new_w = int(original_w * ratio)
        new_h = int(original_h * ratio)
        return img.resize((new_w, new_h), Image.Resampling.LANCZOS) 

    def on_closing(self):
        print("Cerrando aplicación...")
        self.stop_processing()
        self.root.destroy()

# --- Punto de entrada principal ---
if __name__ == "__main__":
    root = tk.Tk()
    app = YoloApp(root)
    root.mainloop()