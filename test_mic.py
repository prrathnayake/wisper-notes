import sounddevice as sd
import numpy as np

print("Testing microphone...\n")

try:
    info = sd.query_devices(kind='input')
    print(f"Device: {info['name']}")
    print(f"Sample rate: {info['default_samplerate']}")
    print(f"Channels: {info['max_input_channels']}")
    print("\nRecording 3 seconds of audio... speak now!")

    audio = sd.rec(
        frames=3 * int(info['default_samplerate']),
        samplerate=int(info['default_samplerate']),
        channels=1,
        dtype=np.float32
    )
    
    sd.wait()
    
    audio_flat = audio.flatten()
    rms = np.sqrt(np.mean(audio_flat**2))
    max_val = np.max(np.abs(audio_flat))
    
    print(f"\nRecording complete!")
    print(f"RMS level: {rms:.6f}")
    print(f"Max amplitude: {max_val:.6f}")
    
    if rms < 0.001:
        print("\nWARNING: Very low audio level. Check your microphone!")
    else:
        print("\nMicrophone is working!")
        
except Exception as e:
    print(f"Error: {e}")
