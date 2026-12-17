import subprocess
import sys
import time
import psutil

def monitor_program(command, interval=0.1):
    """
    Runs a command and tracks its average CPU (%) and peak RAM (MB).
    """
    # Start the target process
    process = subprocess.Popen(command)
    ps_proc = psutil.Process(process.pid)
    
    # Initialize CPU measurement (first call always returns 0.0)
    ps_proc.cpu_percent(interval=None)
    
    cpu_readings = []
    peak_ram_bytes = 0
    
    try:
        while process.poll() is None:
            try:
                # 1. Measure RAM (Resident Set Size)
                mem_info = ps_proc.memory_info()
                current_ram = mem_info.rss
                
                # Include child processes if your program spawns any
                for child in ps_proc.children(recursive=True):
                    current_ram += child.memory_info().rss
                
                if current_ram > peak_ram_bytes:
                    peak_ram_bytes = current_ram
                
                # 2. Measure CPU percentage
                cpu = ps_proc.cpu_percent(interval=None)
                for child in ps_proc.children(recursive=True):
                    cpu += child.cpu_percent(interval=None)
                
                cpu_readings.append(cpu)
                
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                # Process terminated mid-measurement
                break
                
            time.sleep(interval)
            
    except KeyboardInterrupt:
        process.terminate()
        print("\nMonitoring interrupted.")
        return

    # Calculate final metrics
    avg_cpu = sum(cpu_readings) / len(cpu_readings) if cpu_readings else 0.0
    peak_ram_mb = peak_ram_bytes / (1024 * 1024)
    
    print("-" * 40)
    print(f"Exit Code:      {process.returncode}")
    print(f"Average CPU:    {avg_cpu:.2f}%")
    print(f"Peak RAM (RSS): {peak_ram_mb:.2f} MB")
    print("-" * 40)

if __name__ == "__main__":
    # Replace this list with the command used to run your program
    target_command = [sys.executable, "main.py"]
    
    print(f"Running: {' '.join(target_command)}")
    monitor_program(target_command, interval=0.1)
