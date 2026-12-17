The photo model, served fast from cdn.jsdelivr.net (tag model-v2): tinyvit5m_kind_int8.onnx, byte-identical to
app/models/tinyvit5m_kind_int8.onnx; the app checks its SHA-256 (in app/js/photo.js) before use.
Tag model-v1 still serves the earlier DINOv2-small file (two parts) for anyone with an old page open.
Not part of the deployed site (build_dist.py copies only app/).
