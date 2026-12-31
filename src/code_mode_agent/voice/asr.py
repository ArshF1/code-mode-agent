from tinyasr import Model, Partial, Commit, StreamLimitError
from pathlib import Path

from code_mode_agent.voice.microphone import MICROPHONE, Queue, Empty

import sys, asyncio

class TinyASR:
    def __init__(self, microphone: MICROPHONE, queue: Queue, threads=4) -> None:
        self.microphone=microphone
        self.audio_queue=queue

        parent_path=Path(__file__).parent.absolute()
        self.vad=parent_path/"models"/"silero_vad.onnx"
        LANGUAGE={
            "en":parent_path/"models"/"en-ru-uk.tzf",
            "hi":parent_path/"models"/"hi-mr-ur.tzf"
        }

        self.model=Model(
            model=LANGUAGE["en"],
            vad=self.vad,
            threads=threads,
            offline=True
        )

    def _listen(self):
        self.clear_queue()
        
        words=[]
        completed=False

        with self.model.stream() as stream:
            print("Listening...")
            try:
                self.microphone.start()
                while not completed:
                    try:
                        audio=self.audio_queue.get(timeout=0.2)
                    except Empty:
                        if not self.microphone.is_running():
                            break
                        continue

                    for event in stream.push(audio):
                        if isinstance(event, Partial):
                            text = " ".join(w.text for w in event.open + event.tail)
                            print(f"\r\033[K{text}", end="", flush=True)
                        elif isinstance(event, Commit):
                            words.extend(event.words)

                            if event.words:
                                completed=True

            except StreamLimitError as exc:
                print(f"Recording cut short: {exc}", file=sys.stderr)

            except KeyboardInterrupt:
                print("\nRecording interrupted")

            except Exception as e:
                ...

            finally:
                self.microphone.stop()
                self.clear_queue()
            
            for event in stream.finish():
                if isinstance(event, Commit):
                    words.extend(event.words)

        sentence=" ".join(w.text for w in words)
        return sentence

    def clear_queue(self):
        while True:
            try:
                self.audio_queue.get_nowait()
            except Empty:
                break

async def listen():
    mic=MICROPHONE()
    tinyasr=TinyASR(microphone=mic, queue=mic.audio_queue)
    sentence=tinyasr._listen()
    return sentence
    
if __name__=="__main__":
    result=asyncio.run(listen())
    print(result)