from fintone.inference import FinTonePredictor

model = FinTonePredictor("artifacts/fintone-lora", model_version="fintone-lora-v1")
examples = [
    "Management raised full-year margin guidance after stronger demand.",
    "The transaction remains subject to customary regulatory approvals.",
    "Revenue declined and the company breached a debt covenant.",
]

for text in examples:
    print(text)
    print(model.predict(text).model_dump_json(indent=2))

