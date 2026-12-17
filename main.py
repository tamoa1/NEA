import model
import numpy as np
import isolate
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import queue
import threading
import time
import pathlib

class PrismApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Prism")
        self.root.geometry("800x600")
        self.root.configure(bg="black")
        self.root.resizable(False, False)

        self.bg_color = "#000000"
        self.accent_blue = "#6B86F5"
        self.button_blue = "#6B92D6"
        self.button_hover = "#80A4E3"
        self.box_grey = "#9598A1"
        self.progress_green = "#598E4B"

        self.selected_file = None
        self.export_path = None
        self.progress_var = tk.DoubleVar(value=0)
        self.isolator_queue = queue.Queue()
        self.separating = False

    def clear_screen(self):
        for widget in self.root.winfo_children():
            widget.destroy()

    def show_title_screen(self):
        self.clear_screen()

        title = tk.Label(self.root, text="Prism", bg=self.bg_color, fg=self.accent_blue, font=("Consolas", 48, "bold"))

        button = self.create_button("Continue", self.show_input_screen)

        title.pack(pady=50)
        button.pack(pady=20)

    def create_button(self, text, command):
        btn = tk.Button(self.root, text=text, bg=self.button_blue, fg="white", font=("Consolas", 16, "bold"), command=command)
        btn.bind("<Enter>", lambda e: btn.config(bg=self.button_hover))
        btn.bind("<Leave>", lambda e: btn.config(bg=self.button_blue))
        return btn


    def draw_header(self):
        header = tk.Frame(self.container, bg=self.bg_color)
        header.pack(fill=tk.X)
        title = tk.Label(header, text="Prism", bg=self.bg_color, fg=self.accent_blue, font=("Consolas", 24, "bold"))
        title.pack(pady=10)





    def show_input_screen(self):
        self.clear_screen()
        self.container = tk.Frame(self.root, bg=self.bg_color)
        self.container.pack(fill=tk.BOTH, expand=True)
        self.draw_header()


        title = tk.Label(self.container, text="Select Input File", bg=self.bg_color, fg=self.accent_blue, font=("Consolas", 36, "bold"))
        title.pack(pady=50)

        select_button = self.create_button("Select File", self.select_file)
        select_button.pack(pady=20)
        self.isolate_button = self.create_button("Isolate", self.show_isolate_screen)
        self.isolate_button.pack(pady=20)
        self.isolate_button.config(state=tk.DISABLED)






    def select_file(self):
        self.selected_file = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio Files", "*.mp3")]
        )
        if self.selected_file:
            extension = pathlib.Path(self.selected_file).suffix.lower()
            if extension == ".mp3":
                messagebox.showinfo("File Selected", f"Selected file: {self.selected_file}")
                self.isolate_button.config(state=tk.NORMAL)
            else:
                messagebox.showerror("Invalid File", "Please select an MP3 file.")
                self.selected_file = None
                self.isolate_button.config(state=tk.DISABLED)

    def show_isolate_screen(self):
        self.clear_screen()
        self.container = tk.Frame(self.root, bg=self.bg_color)
        self.container.pack(fill=tk.BOTH, expand=True)
        self.draw_header()

        self.status_var = tk.StringVar(value="Preparing audio...")
        status_label = tk.Label(
            self.container,
            textvariable=self.status_var,
            bg=self.bg_color,
            fg="white",
            font=("Consolas", 14)
        )
        status_label.pack(pady=(20, 10))


        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Prism.Horizontal.TProgressbar",
            troughcolor=self.box_grey,
            background=self.progress_green,
            bordercolor=self.box_grey,
            lightcolor=self.progress_green,
            darkcolor=self.progress_green
        )

        self.progress_bar = ttk.Progressbar(
            self.container,
            variable=self.progress_var,
            maximum=100,
            length=500,
            mode="determinate",
            style="Prism.Horizontal.TProgressbar"
        )
        self.progress_bar.pack(pady=10)

        self.progress_label = tk.Label(
            self.container,
            text="0%",
            bg=self.bg_color,
            fg="white",
            font=("Consolas", 14)
        )
        self.progress_label.pack(pady=10)

        self.export_path_var = tk.StringVar(value="No export location selected")
        export_label = tk.Label(
            self.container,
            textvariable=self.export_path_var,
            bg=self.bg_color,
            fg="white",
            font=("Consolas", 11),
            wraplength=650
        )
        export_label.pack(pady=(20, 8))

        export_button = self.create_button("Select Export Location", self.select_export_location)
        export_button.pack(pady=8)

        self.start_button = self.create_button("Start Isolation", self.start_isolation)
        self.start_button.pack(pady=15)

    def select_export_location(self):
        path = filedialog.asksaveasfilename(
            title="Save Isolated Drums",
            defaultextension=".mp3",
            filetypes=[("MP3 audio", "*.mp3")]
        )
        if path:
            self.export_path = path
            self.export_path_var.set(path)

    def update_progress(self, completed, total):
        if total == 0:
            percentage = 0
        else:
            percentage = min(100, completed / total * 100)
        self.progress_var.set(percentage)
        self.progress_label.config(text=f"{percentage:.0f}%")

        if completed >= total:
            self.status_var.set("Isolation complete")
        else:
            self.status_var.set(f"Processing chunk {completed} of {total}")

    def start_isolation(self):
        if self.selected_file is None:
            messagebox.showerror("No Input File", "Choose an input file first.")
            return
        if self.export_path is None:
            messagebox.showerror("No Export Location", "Choose an export location first.")
            return

        weights_path = pathlib.Path(__file__).with_name("weights_epoch1_batch20.npz")

        self.progress_var.set(0)
        self.start_button.config(state=tk.DISABLED)
        self.status_var.set("Preparing audio")


        isolator = threading.Thread(
            target=self.run_separation,
            args=(str(weights_path), self.selected_file, self.export_path),
            daemon=True
        )
        isolator.start()
        self.root.after(100, self.check_isolator)

    def run_separation(self, weights_path, input_file, export_path):
        def report(completed, total):
            self.isolator_queue.put(("progress", completed, total))

        try:
            isolate.separate_file(
                input_file,
                export_path,
                weights_path,
                report
            )
            self.isolator_queue.put(("done",))
        except Exception as error:
            self.isolator_queue.put(("error", str(error)))

    def check_isolator(self):
        try:
            while True:
                message = self.isolator_queue.get_nowait()
                if message[0] == "progress":
                    self.update_progress(message[1], message[2])
                elif message[0] == "done":
                    self.start_button.config(state=tk.NORMAL)
                    messagebox.showinfo("Complete", f"Isolated drums saved to:\n{self.export_path}")
                    return
                elif message[0] == "error":
                    self.status_var.set("Isolation failed")
                    self.start_button.config(state=tk.NORMAL)
                    messagebox.showerror("Isolation Failed", message[1])
                    return
        except queue.Empty:
            pass

        self.root.after(100, self.check_isolator)


if __name__ == "__main__":
    root = tk.Tk()
    app = PrismApp(root)
    app.show_title_screen()
    root.mainloop()