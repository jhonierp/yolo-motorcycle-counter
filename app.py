import tkinter as tk
from tkinter import ttk, filedialog, font
import cv2
from PIL import Image, ImageTk
import threading
from ultralytics import YOLO
import glob

# --- CONSTANTES ---

# MODIFICADO: Lista de clases simplificada y general
COMMON_CLASSES = {
    0: 'person',
    1: 'bicycle',
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    7: 'truck',
}

# --- BLOQUE 1: EL PROCESADOR DE VIDEO (EL TRABAJADOR) ---

class VideoProcessor(threading.Thread):
    """
    Esta clase corre en un hilo separado para manejar todo el procesamiento de video
    y la inferencia de YOLO, evitando que la interfaz gráfica (Tkinter) se congele.
    """
    
    def __init__(self, model_path, video_path, zone_coords, class_ids, on_update_callback, on_stop_callback):
        """
        Inicializa el hilo del procesador.
        
        Args:
            model_path (str): Ruta al archivo .pt del modelo YOLO.
            video_path (str): Ruta al archivo de video.
            zone_coords (tuple): Coordenadas (x1, y1, x2, y2) de la zona de conteo.
            class_ids (list): Lista de IDs de clases a detectar (ej. [2, 3] para 'car' y 'motorcycle').
            on_update_callback (callable): Función a la que llamar cuando hay un nuevo frame (frame, count).
            on_stop_callback (callable): Función a la que llamar cuando el hilo se detiene.
        """
        super().__init__()
        self.daemon = True
        
        # Parámetros de configuración
        self.model_path = model_path
        self.video_path = video_path
        self.zone_x1, self.zone_y1, self.zone_x2, self.zone_y2 = zone_coords
        self.class_ids = class_ids
        
        # Callbacks
        self.on_update_callback = on_update_callback
        self.on_stop_callback = on_stop_callback
        
        # Control del hilo
        self._stop_event = threading.Event()

    def stop(self):
        """Activa el evento para detener el bucle del hilo."""
        self._stop_event.set()

    def run(self):
        """
        El bucle principal del hilo. Se llama automáticamente por .start()
        Aquí es donde ocurre la magia de OpenCV y YOLO.
        """
        cap = None
        try:
            # Cargar modelo y video
            model = YOLO(self.model_path)
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise IOError("No se puede abrir el video.")

            track_positions = {}
            object_count = 0
            
            # MODIFICADO: Set para guardar los IDs que ya fueron contados
            counted_ids = set()

            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    print("Fin del video.")
                    break

                # Ejecutar YOLOv8 tracking
                results_generator = model.track(
                    source=frame, 
                    persist=True, 
                    classes=self.class_ids,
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
                        
                        last_pos = track_positions.get(track_id, "outside")

                        # MODIFICADO: Lógica de conteo más certera
                        # Contar solo si entra Y no ha sido contado antes.
                        if last_pos == "outside" and current_pos == "inside" and track_id not in counted_ids:
                            object_count += 1
                            counted_ids.add(track_id) # Marcar este ID como "contado"
                        
                        # Siempre actualizar la última posición
                        track_positions[track_id] = current_pos

                # --- Dibujar la UI (Rectángulo y Texto) ---
                overlay = frame_with_boxes.copy()
                cv2.rectangle(overlay, (self.zone_x1, self.zone_y1), (self.zone_x2, self.zone_y2), (0, 255, 0), -1)
                frame_with_boxes = cv2.addWeighted(overlay, 0.3, frame_with_boxes, 0.7, 0)
                cv2.rectangle(frame_with_boxes, (self.zone_x1, self.zone_y1), (self.zone_x2, self.zone_y2), (0, 255, 0), 2)
                
                cv2.putText(
                    frame_with_boxes, 
                    f'Conteo: {object_count}', 
                    (50, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    2, (0, 0, 255), 3
                )
                
                self.on_update_callback(frame_with_boxes, object_count)

        except Exception as e:
            print(f"Error en el bucle de video: {e}")
        finally:
            if cap:
                cap.release()
            print("Video finalizado o detenido.")
            self.on_stop_callback()


# --- BLOQUE 2: LA APLICACIÓN (EL CONTROLADOR Y LA VISTA) ---

class YoloApp:
    """
    Esta es la clase principal de la aplicación. Maneja la ventana de Tkinter,
    todos los widgets de la UI y la comunicación con el hilo VideoProcessor.
    """
    
    def __init__(self, root_window):
        """Inicializa la aplicación."""
        self.root = root_window
        self.root.title("Contador de Objetos (YOLO) - Interfaz Avanzada")
        self.root.geometry("1400x950")

        # --- Estado de la aplicación ---
        self.is_running = False
        self.video_thread = None
        self.video_path = None
        self.model = None
        self.loaded_model_path = ""

        # --- Variables de Conteo ---
        self.object_count = 0
        self.zone_x1, self.zone_y1, self.zone_x2, self.zone_y2 = 0, 0, 0, 0
        
        # --- Variables de Previsualización ---
        self.preview_frame = None
        self.preview_photo = None
        
        # --- MODIFICADO: Listas para la selección de clases ---
        self.class_names = list(COMMON_CLASSES.values())
        self.class_ids = list(COMMON_CLASSES.keys())

        # --- Construir la UI ---
        self._create_styles()
        self._create_widgets()
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def _create_styles(self):
        """Configura los estilos de ttk para una apariencia más moderna."""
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

    def _create_widgets(self):
        """Crea y organiza todos los widgets de la interfaz."""
        
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(expand=True, fill=tk.BOTH)

        config_frame = ttk.Labelframe(main_frame, text="Configuración de Detección", padding=10)
        config_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=5)
        
        config_left_frame = ttk.Frame(config_frame)
        config_left_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)

        # Selector de Modelo
        model_frame = ttk.Frame(config_left_frame)
        model_frame.pack(fill=tk.X, pady=5)
        ttk.Label(model_frame, text="Seleccionar Modelo:").pack(side=tk.LEFT, padx=5)
        model_files = glob.glob("*.pt")
        if not model_files: model_files = ["No se encontraron modelos .pt"]
        self.model_combo = ttk.Combobox(model_frame, values=model_files, state="readonly")
        self.model_combo.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=5)
        if "yolo11s.pt" in model_files: self.model_combo.set("yolo11s.pt")
        elif model_files: self.model_combo.current(0)

        # Sliders para la Zona
        zone_frame = ttk.Frame(config_left_frame)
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

        # Lista de Clases (Derecha del panel de config)
        class_frame = ttk.Frame(config_frame)
        class_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))
        
        ttk.Label(class_frame, text="Clases a Detectar (Ctrl+Clic):").pack()
        
        class_scrollbar = ttk.Scrollbar(class_frame, orient=tk.VERTICAL)
        self.class_listbox = tk.Listbox(class_frame, selectmode=tk.MULTIPLE,
                                          yscrollcommand=class_scrollbar.set,
                                          height=8, exportselection=False)
        class_scrollbar.config(command=self.class_listbox.yview)
        
        class_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.class_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # MODIFICADO: Llenar la lista con las clases comunes
        for class_name in self.class_names:
            self.class_listbox.insert(tk.END, class_name)
            
        # Seleccionar "motorcycle" y "car" por defecto
        try:
            default_index_moto = self.class_names.index('motorcycle')
            self.class_listbox.select_set(default_index_moto)
            default_index_car = self.class_names.index('car')
            self.class_listbox.select_set(default_index_car)
        except ValueError:
            pass # No hacer nada si no están en la lista

        # Panel de Controles
        controls_frame = ttk.Frame(main_frame)
        controls_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=5)
        
        self.btn_load = ttk.Button(controls_frame, text="Cargar Video", command=self.load_video)
        self.btn_load.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.btn_start = ttk.Button(controls_frame, text="Iniciar Conteo", command=self.start_processing, state=tk.DISABLED)
        self.btn_start.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.btn_stop = ttk.Button(controls_frame, text="Detener", command=self.stop_processing, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.stats_label = ttk.Label(controls_frame, text="Conteo: 0", style='Stats.TLabel')
        self.stats_label.pack(side=tk.RIGHT, padx=20)
        
        # Panel de Video
        video_frame = ttk.Frame(main_frame, relief=tk.SUNKEN, borderwidth=2)
        video_frame.pack(expand=True, fill=tk.BOTH, pady=5)
        
        self.video_label = tk.Label(video_frame, text="Carga un video para comenzar", bg="black")
        self.video_label.pack(expand=True, fill=tk.BOTH)

    # --- Funciones de Eventos y Callbacks ---

    def on_slider_change(self, value):
        """Callback: Se activa al mover cualquier slider. Actualiza el preview."""
        self.update_preview_canvas()

    def load_video(self):
        """Abre un diálogo para cargar un video y muestra el primer frame."""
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
        """Inicia el procesamiento de video en el hilo 'VideoProcessor'."""
        if self.is_running or not self.video_path:
            return

        try:
            selected_path = self.model_combo.get()
            if not selected_path or not selected_path.endswith(".pt"):
                self.video_label.config(text="Error: Selecciona un modelo .pt válido")
                return
            
            selected_indices = self.class_listbox.curselection()
            if not selected_indices:
                self.video_label.config(text="Error: Selecciona al menos una clase para detectar")
                return
            
            # Mapea los índices de la lista a los IDs de COCO
            selected_class_ids = [self.class_ids[i] for i in selected_indices]

            if self.loaded_model_path != selected_path:
                print(f"Cargando nuevo modelo: {selected_path}")
                self.model = YOLO(selected_path)
                self.loaded_model_path = selected_path
            
            w = int(self.preview_frame.shape[1])
            h = int(self.preview_frame.shape[0])
            zone_coords = self._calculate_zone_coordinates(w, h)
            
            self.is_running = True
            self._set_controls_state(tk.DISABLED)

            self.object_count = 0
            self.stats_label.config(text=f"Conteo: {self.object_count}")

            self.video_thread = VideoProcessor(
                model_path=self.loaded_model_path,
                video_path=self.video_path,
                zone_coords=zone_coords,
                class_ids=selected_class_ids,
                on_update_callback=self.on_frame_update,
                on_stop_callback=self.on_processing_stopped
            )
            self.video_thread.start()
        
        except Exception as e:
            print(f"Error al iniciar: {e}")
            self.on_processing_stopped()

    def stop_processing(self):
        """Solicita al hilo 'VideoProcessor' que se detenga."""
        if self.video_thread:
            print("Solicitando detención del hilo...")
            self.video_thread.stop()
        
    def on_frame_update(self, frame_with_boxes, count):
        """Callback: Se llama desde el hilo 'VideoProcessor' con cada nuevo frame."""
        self.object_count = count
        
        img_rgb = cv2.cvtColor(frame_with_boxes, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(img_rgb)
        
        target_w = self.video_label.winfo_width()
        target_h = self.video_label.winfo_height()
        pil_image = self.resize_image(pil_image, (target_w, target_h))
        
        self.preview_photo = ImageTk.PhotoImage(image=pil_image)
        
        self.root.after(0, self.update_gui)

    def on_processing_stopped(self):
        """Callback: Se llama desde el hilo 'VideoProcessor' cuando termina."""
        self.is_running = False
        self._set_controls_state(tk.NORMAL)
        
        if self.preview_frame is not None:
             self.root.after(100, self.update_preview_canvas)
        else:
             self.video_label.config(image=None, text="Procesamiento detenido.", bg="black")
             
        self.stats_label.config(text=f"Conteo: {self.object_count}")
        print("Procesamiento detenido. UI actualizada.")

    def update_gui(self):
        """Actualiza la imagen de video y la etiqueta de conteo en la UI."""
        if self.is_running:
            self.video_label.config(image=self.preview_photo)
            self.video_label.image = self.preview_photo 
        
        self.stats_label.config(text=f"Conteo: {self.object_count}")
        
    def _set_controls_state(self, state):
        """Habilita o deshabilita todos los controles de la UI."""
        self.btn_load.config(state=state)
        self.btn_start.config(state=state)
        self.btn_stop.config(state=tk.NORMAL if state == tk.DISABLED else tk.DISABLED)
        self.model_combo.config(state="readonly" if state == tk.NORMAL else tk.DISABLED)
        self.center_x_slider.config(state=state)
        self.center_y_slider.config(state=state)
        self.width_slider.config(state=state)
        self.height_slider.config(state=state)
        self.class_listbox.config(state=state)
        
        if state == tk.NORMAL and not self.video_path:
            self.btn_start.config(state=tk.DISABLED)
            
    def on_closing(self):
        """Callback: Se llama al cerrar la ventana principal."""
        print("Cerrando aplicación...")
        self.stop_processing()
        self.root.destroy()
        
    # --- Funciones Utilitarias ---

    def _calculate_zone_coordinates(self, w, h):
        """Lee los sliders y calcula las coordenadas (x1, y1, x2, y2) de la zona."""
        center_x_r = self.center_x_slider.get() / 100.0
        center_y_r = self.center_y_slider.get() / 100.0
        width_r = self.width_slider.get() / 100.0
        height_r = self.height_slider.get() / 100.0
        
        cx = int(w * center_x_r)
        cy = int(h * center_y_r)
        half_w = int(w * width_r / 2)
        half_h = int(h * height_r / 2)
        
        return cx - half_w, cy - half_h, cx + half_w, cy + half_h

    def update_preview_canvas(self):
        """Dibuja el rectángulo de previsualización sobre el primer fotograma."""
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

    def resize_image(self, img, target_size):
        """Redimensiona una imagen PIL para que quepa en un (target_w, target_h) manteniendo la proporción."""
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

# --- PUNTO DE ENTRADA PRINCIPAL ---

if __name__ == "__main__":
    root = tk.Tk()
    app = YoloApp(root)
    root.mainloop()