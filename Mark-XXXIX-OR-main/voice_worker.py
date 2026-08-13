import asyncio
import sounddevice as sd

class VoiceWorker:
    def __init__(self, audio_in_queue: asyncio.Queue = None):
        self.audio_in_queue = audio_in_queue or asyncio.Queue()
        self.stream = None

    async def listen_audio(self, session, loop):
        """Streams microphone input chunks directly into the audio queue."""
        def callback(indata, frames, time, status):
            if status:
                print(f"[AUDIO] ⚠️ {status}")
            if session:
                asyncio.run_coroutine_threadsafe(
                    self.audio_in_queue.put(bytes(indata)), loop
                )

        # 16kHz, 1 channel (mono), 16-bit PCM for Gemini Live API
        self.stream = sd.RawInputStream(
            samplerate=16000,
            channels=1,
            dtype="int16",
            blocksize=1024,
            callback=callback
        )
        
        with self.stream:
            print("[ALTRON] 🎙️ Microphone active & listening...")
            while True:
                await asyncio.sleep(1)

    async def send_realtime(self, session):
        """Sends queued audio chunks to the Gemini Live session."""
        while True:
            data = await self.audio_in_queue.get()
            if session:
                try:
                    await session.send(
                        input={"data": data, "mime_type": "audio/pcm"}
                    )
                except Exception as e:
                    print(f"[ALTRON] ❌ Audio stream error: {e}")
            self.audio_in_queue.task_done()