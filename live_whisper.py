import sys
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import msvcrt
import time
from datetime import datetime

try:
    from colorama import init, Fore, Style
    init(autoreset=True)
    C = Fore.CYAN
    G = Fore.GREEN
    Y = Fore.YELLOW
    R = Fore.RED
    W = Fore.WHITE
    DIM = Style.DIM
    RESET = Style.RESET_ALL
except ImportError:
    C = G = Y = R = W = DIM = RESET = ""

def print_header():
    print(f"{C}{'=' * 60}")
    print(f"{C}|   LIVE WHISPER - Speech to Text Terminal          {C}|")
    print(f"{C}{'=' * 60}{RESET}")
    print(f"{DIM}|   Real-time voice transcription with local AI       |{RESET}")
    print(f"{C}{'-' * 60}{RESET}")

def main():
    print_header()
    print(f"\n{G}Loading Whisper model...{RESET}")
    
    model = WhisperModel("base", device="cpu", compute_type="int8")
    
    try:
        info = sd.query_devices(kind='input')
        sample_rate = int(info['default_samplerate'])
        mic_name = info['name'][:40]
        print(f"{G}[OK] Model loaded")
        print(f"{G}[OK] Microphone: {mic_name}")
        print(f"{G}[OK] Sample rate: {sample_rate}Hz")
    except Exception as e:
        print(f"{R}[X] Audio device error: {e}")
        sample_rate = 16000
    
    print(f"\n{DIM}Controls:{RESET}")
    print(f"  {G}[ENTER]{RESET}  Start/Stop recording")
    print(f"  {Y}[ESC]{RESET}   Exit application")
    print(f"\n{C}{'-' * 60}{RESET}")
    
    is_recording = False
    full_text = ""
    start_time = None
    audio_buffer = []
    stream = None
    
    print(f"\n{G}> Press ENTER to start recording{RESET}\n")
    
    while True:
        if msvcrt.kbhit():
            key = msvcrt.getch()
            
            if key == b'\x1b':
                if is_recording:
                    is_recording = False
                    stream.stop()
                    stream.close()
                print(f"\n\n{Y}Goodbye!{RESET}")
                break
                
            elif key == b'\r':
                if not is_recording:
                    is_recording = True
                    full_text = ""
                    audio_buffer = []
                    start_time = datetime.now()
                    
                    print(f"\n\n{G}* RECORDING{Style.RESET_ALL} {Y}Speak now...{RESET}")
                    print(f"{C}{'-' * 60}")
                    print(f"{DIM}Press ENTER to stop recording{RESET}\n")
                    
                    def callback(indata, frames, time_info, status):
                        if status:
                            pass
                        mono = np.mean(indata, axis=1) if indata.ndim > 1 else indata.flatten()
                        audio_buffer.append(mono.copy())
                    
                    stream = sd.InputStream(
                        channels=1,
                        samplerate=sample_rate,
                        blocksize=2048,
                        callback=callback,
                        dtype=np.float32
                    )
                    stream.start()
                    
                else:
                    is_recording = False
                    stream.stop()
                    stream.close()
                    stream = None
                    
                    elapsed = datetime.now() - start_time
                    minutes, seconds = divmod(elapsed.seconds, 60)
                    
                    print(f"\n\n{C}{'-' * 60}")
                    print(f"{Y}* Processing...{RESET}")
                    
                    audio_data = np.concatenate(audio_buffer)
                    
                    if sample_rate != 16000:
                        ratio = 16000 / sample_rate
                        new_len = int(len(audio_data) * ratio)
                        indices = np.linspace(0, len(audio_data) - 1, new_len).astype(int)
                        audio_data = audio_data[indices]
                    
                    audio_float32 = audio_data.astype(np.float32)
                    rms = np.sqrt(np.mean(audio_float32**2))
                    
                    if rms > 0.005:
                        segments, _ = model.transcribe(audio_float32, language="en", beam_size=1)
                        text = " ".join([s.text.strip() for s in segments if s.text.strip()])
                        
                        if text:
                            print(f"\n{G}[OK] Transcription:{RESET}")
                            print(f"{W}{text}{RESET}")
                            
                            import pyperclip
                            pyperclip.copy(text)
                            print(f"\n{G}[OK] Copied to clipboard!{RESET}")
                        else:
                            print(f"{Y}[!] No speech detected in audio{RESET}")
                    else:
                        print(f"{Y}[!] Audio level too low ({rms:.4f}){RESET}")
                    
                    print(f"\n{DIM}Duration: {minutes}m {seconds}s{RESET}")
                    print(f"\n{G}> Press ENTER to record again {Y}(or ESC to exit){RESET}\n")
        
        time.sleep(0.05)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{Y}Goodbye!{RESET}")
    except Exception as e:
        print(f"\n{R}Error: {e}{RESET}")
