import sounddevice as sd
import threading
from queue import Queue, Empty

class MICROPHONE:
    def __init__(self) -> None:
        self.sample_rate=16000 # 16000 samples captured per second
        self.block_size=512 # 512 read at a time
        self.running=threading.Event()
        self.thread: threading.Thread|None=None
        self.audio_queue=Queue(maxsize=1000)

    def start(self):
        if self.thread is not None and self.thread.is_alive():
            return

        self.running.set()
        self.thread=threading.Thread(
            target=self._listen,
            daemon=True
        )
        self.thread.start()

    def stop(self):
        self.running.clear()
        if self.thread is not None:
            self.thread.join()
            self.thread=None

    def _listen(self):
        try:
            with sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=1, # mono audio
                dtype="int16" # each sample is of a 16 bit signed integer
            ) as stream:
                while self.running.is_set():
                    audio, overflow= stream.read(frames=self.block_size)
                    if overflow:
                        return "Overflow"
                    self.audio_queue.put_nowait(bytes(audio))
        except Exception as e:
            ...
        finally:
            self.running.clear()

    def is_running(self):
        return self.running.is_set()

if __name__=="__main__":
    from time import sleep
    mic=MICROPHONE()
    mic.start()
    sleep(10)
    mic.stop()