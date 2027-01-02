# leaf-check

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A farmer sees spots on a bean leaf. Is it rust, angular leaf spot, or nothing to worry about? This
tool answers from one phone photo, without a network, and says "cannot tell" when the photo is bad
or shows something else.

```
$ leafcheck check rust.jpg
bean rust (92%)

$ leafcheck check shaky.jpg
Cannot tell. The photo is blurred. Hold the phone still and tap the leaf to focus.

$ leafcheck check tomato.jpg
Cannot tell. This does not look like the bean leaves the model has seen.
```

## Results

128 test photos the model never saw, and the same photos damaged in ways that happen in a field.

| The 128 test photos | Gets an answer | Right when answered | Right if forced to answer |
| --- | --- | --- | --- |
| As taken | 84.4% | 98.1% | 92.2% |
| Turned upside down | 79.7% | 97.1% | 90.6% |
| Compressed by a messaging app | 82.0% | 98.1% | 93.8% |
| Half the light | 84.4% | 99.1% | 93.0% |
| A quarter of the light | 81.2% | 97.1% | 92.2% |
| An eighth of the light | 1.6% | 100.0% | 93.8% |
| Slightly out of focus | 79.7% | 99.0% | 91.4% |
| Badly out of focus | 0.0% | - | 79.7% |
| Half the light, and grainy | 57.8% | 97.3% | 90.6% |
| Moved while taking it | 60.2% | 97.4% | 87.5% |

- **Answering less makes the answers better.** Forced to name something every time, it is right on
  92.2% of photos. Allowed to say "cannot tell", it answers 84.4% and is right on 98.1% of those.
- **No sick leaf was passed as healthy.** None of the 86 diseased leaves got the answer "healthy", in
  any row of the table. With so few leaves, the true rate could still be as high as 3.4% (95%
  limit). The usual mistake is taking rust for angular leaf spot: 5 of 43.
- **Grain and movement cost answers, not correctness.** About 40% of those photos are turned away,
  and what remains is right as often as for a good photo, within a point.
- **Seven test photos have a near copy in training**, probably the same leaf taken twice. Without
  them, 91.7% instead of 92.2%.
- **It runs on a laptop.** Under half a second per photo on an old one with two cores (Intel
  Core i5-4300M) and no graphics card.

## When it should not answer

- **Other plants.** 208 photos of 26 kinds of leaves, from apple to tomato, healthy and sick: all
  refused.
- **Bad photos.** The first version refused too much. Its blur limit sat just below the blurriest
  undamaged validation photo, so it turned away every slightly blurred test photo and half of the dim
  ones, although the model could read them. The sharpness score also fell with the light, so dark
  photos were called blurred. Now the score is relative to contrast, and the limits sit where the
  model makes more mistakes on damaged validation photos. Answers went from 0% to 79.7% for slight
  blur and from 51.6% to 84.4% for half the light, with one wrong diagnosis in each case.
- **What that means for the table.** I noticed the problem in the test scores and set the new limits
  on validation photos only. The test photos still played a part in the decision to change them.
- **The darkness limit is still cautious.** At an eighth of the light nearly every photo is refused,
  but the model would have been right on 93.8% of them.
- **Black and white photos.** With the colour taken out, 93 of the 133 validation photos still got an
  answer. Six were wrong, and three of those called a sick leaf healthy. Such a photo is now sent
  back. Every bean photo has at least five times the colour that is asked for, also after the
  damage in the table.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

leafcheck download                   # 236 MB: photos, the vision model, other plants
leafcheck evaluate                   # the tables above, about 2,650 photos through the model
leafcheck train
leafcheck check leaf.jpg             # one leaf, filling most of the photo
leafcheck check phone/               # every photo in it and the folders below, --json for a script
pytest                               # drawn pictures, no download
```

Several photos or a folder give one line each:

```
$ leafcheck check phone/
phone/row1.jpg: bean rust (99%)
phone/row2.jpg: healthy leaf (97%)
phone/row3.jpg: Cannot tell. The photo is blurred. Hold the phone still and tap the leaf to focus.
phone/row4.jpg: Cannot tell. This does not look like the bean leaves the model has seen.
```

Previews that a phone or a Mac keeps under names starting with a dot are left out.

With `--json` each line is an object with the diagnosis, its probability and, if there is none, the
reason. `check` exits with 0 if every photo got a diagnosis, 1 if one is "cannot tell" and 2 if one
could not be read, so a script can ask for another photo.

## How it works

| Module | Responsibility |
| --- | --- |
| `data.py` | Download fixed versions, verify checksums, turn photos upright |
| `quality.py` | Cut off a plain border. Too small, dark, bright, blurred or without colour: reasons to ask again |
| `embed.py` | Photo to 768 numbers with a small vision model |
| `model.py` | Classifier on those numbers, and the two rules for "cannot tell" |
| `evaluate.py` | Unseen photos, damaged copies, leaves of other plants |

- **No training on a graphics card.** The vision model is
  [DINOv2 small](https://huggingface.co/onnx-community/dinov2-small), 24 MB and used as it is. Only a
  logistic regression on top learns about beans, which takes seconds.
- **Unfamiliar is measured, not guessed.** A classifier with three answers gives one of them for a
  photo of a shoe. So each photo is compared with its five closest training photos, and anything less
  similar than 98% of the validation photos is refused.
- **A plain border is cut off first.** The model has never seen a leaf in a white frame, so only 3 of
  the 133 validation photos got an answer with one around them. Without it 118 do, 116 of them
  right, against 121 and 119 for the same photos as taken. The step leaves all 128 test photos as
  they are, and the other plants are still all refused. Only an even colour is cut, so a
  screenshot with a clock or buttons above the photo keeps them.
- **Damage is part of the test.** Phone photos get compressed by messaging apps, taken at dusk and
  out of focus. The same test photos are scored again after each of these.

## Limits

- It knows two diseases. A leaf with a third one, or with insect damage, still gets one of three
  answers unless it looks unlike everything in training.
- All bean photos come from one collection in Uganda. Other varieties and other phones may do worse,
  and the photos were cut to 500 by 500 pixels before I got them.
- A close-up of part of a leaf is risky. Cut down to the middle quarter, 100 of the 133 validation
  photos got an answer and two of the 89 sick leaves were called healthy. In a bluish light it was
  one. Neither case is in the table above.
- Only the middle square of a photo is looked at. In a long one, a leaf near the end is missed.
- The test set is small: 128 photos, so one photo is 0.8 points.
- The damage is simulated, and one kind at a time. A real photo at dusk is dim, grainy and shaken at
  once.
- It is a second opinion, not a diagnosis. Ask an extension officer before spraying or pulling a crop.

## Data

- Bean photos: [iBean](https://github.com/AI-Lab-Makerere/ibean/) by the Makerere AI Lab, MIT, taken
  in Uganda with smartphones and labelled by experts from the National Crops Resources Research
  Institute.
- Leaves of other plants: the test part of
  [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset), CC BY 4.0, used only to check that they
  are refused.
- Vision model: DINOv2 small by Meta AI, Apache 2.0, converted to ONNX.

None of these files are part of this repo.

## License

MIT
