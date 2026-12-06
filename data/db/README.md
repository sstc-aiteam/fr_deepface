# Face database

One folder per identity, images inside. Used by `DeepFace.find()` / `experiments/03_recognize_in_db.py`.

```
data/db/
  alice/
    1.jpg
    2.jpg
  bob/
    1.jpg
```

Nothing here is checked into git (see `.gitignore`) — add your own images locally.

## Sample data

`person_01` .. `person_13` are pre-populated from DeepFace's own unit-test fixtures
(MIT-licensed, published by the maintainer specifically for exercising face
verification/recognition: https://github.com/serengil/deepface/tree/master/tests/unit/dataset).
Identities are anonymous (`person_NN`, not real names) and grouped using the
same/different labels from that repo's `face-recognition-pivot.csv`. `data/raw/pairs.csv`
holds those same/different pairs for `experiments/05_benchmark_models.py`.

To refetch or re-derive this set, see the identity clustering done in this session
(union-find over `face-recognition-pivot.csv`'s same/different pairs).
