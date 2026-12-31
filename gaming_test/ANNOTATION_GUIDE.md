# Game-chat test set: how to write and label it

Owner: Adel, Khaled, Abdallah

**Current state:** `gold.csv` holds 196 invented messages with one set of labels (no agreement score).
The steps below are for labelling them yourselves. Do not open `gold.csv` or `labelled_messages.csv`
before you finish your sheet. `score` replaces `gold.csv`; then run `python -m dialectguard.build_dataset`.

This set answers one question: **does a model trained on social media still work
on game chat?** It is only for testing, never for training.

## Writing messages (each person writes about 70)

- Invent them. Do **not** copy real people's chats, names, phone numbers or accounts.
- Write like players type: short, dialect, slang, English game words, Arabizi.
- About half clean, a quarter offensive, a quarter hate.
- Include the hard cases:
  - friendly banter that uses a rough word ("يا واد يا جامد")
  - religious phrases used normally ("الله يسامحك على اللعبة دي")
  - abuse with no swear word ("محدش عايزك في التيم، امشي خالص")
  - gaming talk that sounds violent but is not ("هقتلك الجيم الجاي")

## Labels

| Label | Meaning |
|---|---|
| `clean` | Normal talk, including banter and in-game "violence" |
| `offensive` | Insults, swearing or humiliation aimed at someone |
| `hate` | Attacks a person or group for religion, gender, nationality, race, disability or similar |

If a message is both offensive and hate, choose `hate`.

## Rules

1. Label your own sheet **alone**. Do not discuss before both people have finished,
   otherwise the agreement score means nothing.
2. Judge the message as written, as if a 12-year-old received it.
3. Report the agreement and Cohen's kappa that `dialectguard.gaming score` prints.

Be honest about this set in the report: it is small, invented,
and not a sample of real players.
