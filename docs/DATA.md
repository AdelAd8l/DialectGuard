# Datasets

Owner: Khaled

| Dataset | Dialect | Source | Licence / terms | Original labels |
|---|---|---|---|---|
| OSACT 2022 Arabic Hate Speech | mixed | [shared task page](https://sites.google.com/view/arabichate2022/home) | "research purposes only (non-commercial use)" | OFF / NOT_OFF, HS types |
| Egyptian Arabic Hate Speech | Egyptian | [Hugging Face](https://huggingface.co/datasets/IbrahimAmin/egyptian-arabic-hate-speech) | MIT | neutral, offensive, sexism, religious discrimination, racism |
| L-HSAB | Levantine | [GitHub](https://github.com/Hala-Mulki/L-HSAB-First-Arabic-Levantine-HateSpeech-Dataset) | **no licence stated** | normal, abusive, hate |
| T-HSAB | Tunisian | [GitHub](https://github.com/Hala-Mulki/T-HSAB-A-Tunisian-Hate-Speech-and-Abusive-Dataset) | **no licence stated** | normal, abusive, hate |
| MPOLD (external test only) | mixed; Facebook, Twitter, YouTube | [GitHub](https://github.com/shammur/Arabic-Offensive-Multi-Platform-SocialMedia-Comment-Dataset) | Apache-2.0 | offensive or not, with hate / vulgar sub-label |

**Use these for coursework, cite their authors, and do not re-upload the data.**
The files contain real offensive posts and some personal details, so `data/` is
excluded from Git. Do not put real examples from it in slides without masking
names, numbers and slurs.

## Known limits

- **Dialect and dataset are the same thing here.** Each dialect comes from one
  dataset with its own annotators and rules. A per-dialect gap may come from the
  dialect, the labelling, or the topic. We cannot separate them.
- **"mixed" is not a dialect.** OSACT has no dialect labels.
- **No Gulf-only or Moroccan/Algerian data.**
- **The Egyptian set was balanced and augmented by its authors** and pre-cleaned
  (stop words and punctuation removed), so it looks different from the others and
  its scores are probably optimistic.
- **Social media, not game chat.** The only game-chat check is `gaming_test/`: 196 invented messages
  with one set of labels, so it is not evidence about real players.
- **Single messages only.** No conversation context, so the "previous message"
  experiment in the proposal is future work.

## Franco-Arabic

The datasets hold almost no Franco. `preprocess.py` converts it with a word list
(mostly Egyptian) plus letter rules, and `marbert_franco` is also trained on
**synthetic** Franco copies of the Arabic data (`franco.py`). The `franco` scores
are measured on a synthetic rewrite of the test set made by the same generator,
so they favour that model and are not proof of performance on real players'
Franco. Put Franco messages in the game-chat set to check that. Franco with none
of the listed words and no numbers is converted when most of its words are
unknown to a small English word list.

## Word list in the app

`blocklist.py` always flags a short list of severe insults, whatever the model
says. It is part of the app only and is **not** included in any reported model
score. It can be dodged by new spellings, and it cannot judge context.

## Citations

- Mubarak, H., Al-Khalifa, H., Al-Thubaity, A. (2022). *Overview of OSACT5 Shared Task on Arabic Offensive Language and Hate Speech Detection.* OSACT workshop, LREC.
- Ahmed, I., Abbas, M., Hatem, R., Ihab, A., Fahkr, M. W. (2022). *Fine-tuning Arabic Pre-Trained Transformer Models for Egyptian-Arabic Dialect Offensive Language and Hate Speech Detection and Classification.* ESOLEC. doi:10.1109/ESOLEC54569.2022.10009167
- Mulki, H., Haddad, H., Bechikh Ali, C., Alshabani, H. (2019). *L-HSAB: A Levantine Twitter Dataset for Hate Speech and Abusive Language.* Workshop on Abusive Language Online.
- Haddad, H., Mulki, H., Oueslati, A. (2019). *T-HSAB: A Tunisian Hate Speech and Abusive Dataset.* ICALP.
- Chowdhury, S. A., Mubarak, H., Abdelali, A., Jung, S., Jansen, B. J., Salminen, J. (2020). *A Multi-Platform Arabic News Comment Dataset for Offensive Language Detection.* LREC.
- Abdul-Mageed, M., Elmadany, A., Nagoudi, E. M. B. (2021). *ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic.* ACL.
- Antoun, W., Baly, F., Hajj, H. (2020). *AraBERT: Transformer-based Model for Arabic Language Understanding.* OSACT.
- Inoue, G., Alhafni, B., Baimukan, N., Bouamor, H., Habash, N. (2021). *The Interplay of Variant, Size, and Task Type in Arabic Pre-trained Language Models.* WANLP.
