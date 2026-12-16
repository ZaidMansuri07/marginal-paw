Phone speed test for the browser photo model (local only).
- photos/ holds 3 COMPETITION photos -> must never be committed or published (add tools/phone_bench/photos,
  model.onnx, refs.json, results.jsonl and node_modules to .gitignore).
- Run: python make_refs.py ; python serve.py ; adb reverse tcp:8765 tcp:8765 ; open http://localhost:8765/ on the phone.
