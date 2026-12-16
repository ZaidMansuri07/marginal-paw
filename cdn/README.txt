The photo model split in two parts (under jsDelivr's 20 MB file limit) so the app can load it fast from
cdn.jsdelivr.net (tag model-v1). Joined, they are byte-identical to app/models/dinov2_s_image_int8_mixed.onnx
(SHA-256 352ebc25bda905714e267f49bc070f5b1dbae37f26827c3b014ea77aa6fe4e1d); the app checks that hash before use.
Not part of the deployed site (build_dist.py copies only app/).
