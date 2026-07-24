class Transcriber:
    def transcribe(
        self,
        filepath: str,
    ):

        print(f"Transcribing {filepath}")

        return [{"start": 0, "end": 2, "text": "Hello world."}]
