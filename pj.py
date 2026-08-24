import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image
import os
from ultralytics import YOLO
from datetime import datetime
import cv2

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")

class DetectionApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("🏗️ BuildDetect Pro")
        self.geometry("1400x900")
        
        # Couleurs du thème
        self.colors = {
            'primary': '#10B981', 'secondary': '#059669', 'accent': '#F59E0B',
            'danger': '#EF4444', 'info': '#3B82F6', 'warning': '#F97316',
            'bg_dark': '#1F2937', 'bg_card': '#374151', 'text': '#F9FAFB', 'text_muted': '#9CA3AF'
        }
        
        self.model = None
        self.current_image_path = None
        
        # Couleurs des boîtes de détection (BGR pour OpenCV)
        self.class_colors = {
            'fissure': (239, 68, 68),
            'humidite': (59, 130, 246),
            'ecaillage': (249, 115, 22)
        }
        
        self.create_interface()
        self.load_model()
        
    def create_interface(self):
        # Frame principal transparent
        main_container = ctk.CTkFrame(self, fg_color="transparent")
        main_container.pack(fill="both", expand=True, padx=10, pady=10)
        
        # === COLONNE GAUCHE (Sidebar) ===
        sidebar = ctk.CTkFrame(main_container, width=280, corner_radius=15, fg_color=self.colors['bg_dark'])
        sidebar.pack(side="left", fill="y", padx=(0, 10))
        sidebar.pack_propagate(False) # Empêche la sidebar de rétrécir
        
        # Logo
        ctk.CTkLabel(sidebar, text="🏗️", font=ctk.CTkFont(size=48)).pack(pady=20)
        ctk.CTkLabel(sidebar, text="BuildDetect", font=ctk.CTkFont(size=26, weight="bold"), text_color=self.colors['primary']).pack()
        ctk.CTkLabel(sidebar, text="PRO", font=ctk.CTkFont(size=14), text_color=self.colors['text_muted']).pack(pady=5)
        
        # Boutons
        self.load_btn = ctk.CTkButton(sidebar, text="📂 Charger Image", command=self.load_image, height=45,
            font=ctk.CTkFont(size=14, weight="bold"), fg_color=self.colors['primary'], hover_color=self.colors['secondary'], corner_radius=10)
        self.load_btn.pack(pady=10, padx=15, fill="x")
        
        self.analyze_btn = ctk.CTkButton(sidebar, text="🔍 Analyser", command=self.analyze_image, height=45,
            font=ctk.CTkFont(size=14, weight="bold"), fg_color=self.colors['accent'], hover_color='#D97706', corner_radius=10, state="disabled")
        self.analyze_btn.pack(pady=10, padx=15, fill="x")
        
        ctk.CTkFrame(sidebar, height=2, fg_color=self.colors['primary']).pack(pady=20, padx=15, fill="x")
        
        # Statistiques
        ctk.CTkLabel(sidebar, text="📊 Statistiques", font=ctk.CTkFont(size=16, weight="bold"), text_color=self.colors['text']).pack(pady=10)
        
        self.stat_fissure = ctk.CTkLabel(sidebar, text="🔴 Fissures: 0", font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.colors['danger'], fg_color=self.colors['bg_card'], corner_radius=8)
        self.stat_fissure.pack(pady=5, padx=15, fill="x")
        
        self.stat_humidite = ctk.CTkLabel(sidebar, text="💧 Humidité: 0", font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.colors['info'], fg_color=self.colors['bg_card'], corner_radius=8)
        self.stat_humidite.pack(pady=5, padx=15, fill="x")
        
        self.stat_ecaillage = ctk.CTkLabel(sidebar, text="🟠 Écaillage: 0", font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.colors['warning'], fg_color=self.colors['bg_card'], corner_radius=8)
        self.stat_ecaillage.pack(pady=5, padx=15, fill="x")
        
        ctk.CTkFrame(sidebar, height=2, fg_color=self.colors['primary']).pack(pady=20, padx=15, fill="x")
        
        # Seuil
        ctk.CTkLabel(sidebar, text="⚙️ Seuil de confiance", font=ctk.CTkFont(size=14, weight="bold"), text_color=self.colors['text']).pack(pady=10)
        self.conf_slider = ctk.CTkSlider(sidebar, from_=0, to=100, command=self.update_conf_label, button_color=self.colors['primary'])
        self.conf_slider.set(50)
        self.conf_slider.pack(pady=10, padx=15, fill="x")
        self.conf_value_label = ctk.CTkLabel(sidebar, text="50%", font=ctk.CTkFont(size=18, weight="bold"), text_color=self.colors['primary'])
        self.conf_value_label.pack(pady=5)
        
        ctk.CTkFrame(sidebar, height=2, fg_color=self.colors['primary']).pack(pady=20, padx=15, fill="x")
        
        # Historique
        ctk.CTkLabel(sidebar, text="📝 Historique", font=ctk.CTkFont(size=14, weight="bold"), text_color=self.colors['text']).pack(pady=10)
        self.history_text = ctk.CTkTextbox(sidebar, height=100, font=ctk.CTkFont(size=10), corner_radius=8, fg_color=self.colors['bg_card'])
        self.history_text.pack(pady=10, padx=15, fill="x")
        
        self.export_btn = ctk.CTkButton(sidebar, text="💾 Exporter Rapport", command=self.export_report, height=35,
            font=ctk.CTkFont(size=12, weight="bold"), fg_color=self.colors['secondary'], corner_radius=8, state="disabled")
        self.export_btn.pack(pady=15, padx=15, fill="x")
        
        # === COLONNE DROITE (Zone principale avec GRILLE STRICTE) ===
        right_panel = ctk.CTkFrame(main_container, corner_radius=15, fg_color=self.colors['bg_card'])
        right_panel.pack(side="right", fill="both", expand=True)
        
        # Configuration de la grille : 2 lignes. Ligne 0 (Image) = 2/3, Ligne 1 (Résultats) = 1/3
        right_panel.grid_rowconfigure(0, weight=2, minsize=300)
        right_panel.grid_rowconfigure(1, weight=1, minsize=200)
        right_panel.grid_columnconfigure(0, weight=1)
        
        # Titre
        title_frame = ctk.CTkFrame(right_panel, fg_color="transparent")
        title_frame.grid(row=0, column=0, sticky="ew", padx=20, pady=10)
        ctk.CTkLabel(title_frame, text="Analyse de Dégradations", font=ctk.CTkFont(size=22, weight="bold"), text_color=self.colors['text']).pack(side="left")
        
        # Zone Image (Haut)
        image_frame = ctk.CTkFrame(right_panel, corner_radius=12, fg_color=self.colors['bg_dark'])
        image_frame.grid(row=0, column=0, sticky="nsew", padx=20, pady=(60, 10))
        
        self.image_label = ctk.CTkLabel(image_frame, text="📷 Cliquez sur 'Charger Image' pour commencer",
            font=ctk.CTkFont(size=16), text_color=self.colors['text_muted'])
        self.image_label.pack(expand=True, fill="both", padx=20, pady=20)
        
        # Zone Résultats (Bas) - TOUJOURS VISIBLE
        result_frame = ctk.CTkFrame(right_panel, corner_radius=12, fg_color=self.colors['bg_dark'])
        result_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=10)
        
        ctk.CTkLabel(result_frame, text=" Résultats de l'analyse",
            font=ctk.CTkFont(size=18, weight="bold"), text_color=self.colors['primary']).pack(pady=10)
        
        self.result_text = ctk.CTkTextbox(result_frame, font=ctk.CTkFont(size=14), wrap="word",
            corner_radius=8, fg_color="#2D3748", text_color="#F9FAFB", border_width=2, border_color=self.colors['primary'])
        self.result_text.pack(pady=10, padx=20, fill="both", expand=True)
        
        # Barre de statut tout en bas
        status_frame = ctk.CTkFrame(right_panel, fg_color="transparent")
        status_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=5)
        
        self.progress_bar = ctk.CTkProgressBar(status_frame, fg_color=self.colors['bg_card'], progress_color=self.colors['primary'], height=8)
        self.progress_bar.pack(fill="x", pady=5)
        self.progress_bar.set(0)
        
        self.status_label = ctk.CTkLabel(status_frame, text="⏳ Chargement du modèle...", font=ctk.CTkFont(size=13), text_color=self.colors['text_muted'])
        self.status_label.pack(pady=5)
        
    def load_model(self):
        try:
            self.model = YOLO("best.pt")
            self.status_label.configure(text="✅ Modèle chargé avec succès!", text_color=self.colors['primary'])
            self.analyze_btn.configure(state="normal")
        except Exception as e:
            self.status_label.configure(text=f"❌ Erreur: {str(e)}", text_color=self.colors['danger'])
            messagebox.showerror("Erreur", f"Impossible de charger 'best.pt':\n{str(e)}")
    
    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if file_path:
            try:
                self.current_image_path = file_path
                image = Image.open(file_path)
                # On limite strictement la taille d'affichage
                max_size = (900, 450)
                image.thumbnail(max_size, Image.Resampling.LANCZOS)
                
                photo = ctk.CTkImage(light_image=image, dark_image=image, size=image.size)
                self.image_label.configure(image=photo, text="")
                self.image_label.image = photo
                
                self.status_label.configure(text=f"✅ {os.path.basename(file_path)}", text_color=self.colors['primary'])
                self.analyze_btn.configure(state="normal")
            except Exception as e:
                messagebox.showerror("Erreur", f"Erreur image:\n{str(e)}")
    
    def analyze_image(self):
        if not self.current_image_path or not self.model:
            return
        
        self.progress_bar.set(0.3)
        self.status_label.configure(text="🔍 Analyse en cours...", text_color=self.colors['accent'])
        self.update()
        
        try:
            confidence_threshold = self.conf_slider.get() / 100
            results = self.model(self.current_image_path, conf=confidence_threshold)
            
            self.draw_custom_boxes(results)
            self.process_results(results)
            
            self.progress_bar.set(1.0)
            self.status_label.configure(text="✅ Analyse terminée!", text_color=self.colors['primary'])
            self.export_btn.configure(state="normal")
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur analyse:\n{str(e)}")
    
    def draw_custom_boxes(self, results):
        if not results: return
        
        result = results[0]
        img = result.orig_img.copy()
        
        for box in result.boxes:
            cls = int(box.cls[0])
            cls_name = self.model.names[cls].lower()
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = self.class_colors.get(cls_name, (255, 255, 255))
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 4)
            label = f"{cls_name} {conf:.2f}"
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        max_size = (900, 450)
        img_pil.thumbnail(max_size, Image.Resampling.LANCZOS)
        
        photo = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=img_pil.size)
        self.image_label.configure(image=photo, text="")
        self.image_label.image = photo
    
    def process_results(self, results):
        if not results or not results[0].boxes:
            self.result_text.delete("1.0", "end")
            self.result_text.insert("1.0", "✅ Aucune dégradation détectée sur cette image.")
            self.reset_stats()
            return
        
        counts = {'fissure': 0, 'humidite': 0, 'ecaillage': 0}
        confidences = {'fissure': [], 'humidite': [], 'ecaillage': []}
        
        for box in results[0].boxes:
            cls_name = self.model.names[int(box.cls[0])].lower()
            conf = float(box.conf[0]) * 100
            if cls_name in counts:
                counts[cls_name] += 1
                confidences[cls_name].append(conf)
        
        self.stat_fissure.configure(text=f" Fissures: {counts['fissure']}")
        self.stat_humidite.configure(text=f"💧 Humidité: {counts['humidite']}")
        self.stat_ecaillage.configure(text=f"🟠 Écaillage: {counts['ecaillage']}")
        
        self.result_text.delete("1.0", "end")
        total = sum(counts.values())
        
        if total == 0:
            self.result_text.insert("1.0", "✅ Aucune dégradation détectée (Fissure, Humidité, Écaillage).")
            return
        
        report = f"📊 RAPPORT D'ANALYSE\n{'═'*50}\n\nTotal dégradations détectées : {total}\n\n"
        
        for key in ['fissure', 'humidite', 'ecaillage']:
            if counts[key] > 0:
                avg_conf = sum(confidences[key]) / len(confidences[key])
                min_conf = min(confidences[key])
                max_conf = max(confidences[key])
                emoji = '🔴' if key == 'fissure' else '💧' if key == 'humidite' else '🟠'
                report += f"{emoji} {key.upper()} : {counts[key]} zone(s) détectée(s)\n"
                report += f"    Confiance : {min_conf:.1f}% - {max_conf:.1f}% (moy: {avg_conf:.1f}%)\n\n"
        
        report += f"\n💡 RECOMMANDATIONS :\n{'─'*50}\n"
        if counts['fissure'] > 0:
            report += "⚠️ FISSURE : Structure potentiellement compromise.\n   → Consulter un ingénieur en structure\n   → Surveiller l'évolution dans le temps\n\n"
        if counts['humidite'] > 0:
            report += "💧 HUMIDITÉ : Risque de moisissures et détérioration.\n   → Vérifier les fuites et l'étanchéité\n   → Améliorer la ventilation\n\n"
        if counts['ecaillage'] > 0:
            report += "🟠 ÉCAILLAGE : Dégradation de surface.\n   → Nettoyer la zone affectée\n   → Appliquer un enduit de réparation\n\n"
        
        self.result_text.insert("1.0", report)
        self.update_history(total)
    
    def reset_stats(self):
        self.stat_fissure.configure(text=" Fissures: 0")
        self.stat_humidite.configure(text="💧 Humidité: 0")
        self.stat_ecaillage.configure(text="🟠 Écaillage: 0")
    
    def update_history(self, total):
        timestamp = datetime.now().strftime("%H:%M:%S")
        entry = f"[{timestamp}] - {total} détection(s)\n"
        current = self.history_text.get("1.0", "end").strip()
        if current:
            self.history_text.insert("1.0", entry)
        else:
            self.history_text.insert("1.0", entry)
    
    def update_conf_label(self, value):
        self.conf_value_label.configure(text=f"{int(value)}%")
    
    def export_report(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Texte", "*.txt")])
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(self.result_text.get("1.0", "end"))
                messagebox.showinfo("Succès", f"Rapport exporté avec succès !\n{file_path}")
            except Exception as e:
                messagebox.showerror("Erreur", f"Erreur export:\n{str(e)}")

if __name__ == "__main__":
    app = DetectionApp()
    app.mainloop()