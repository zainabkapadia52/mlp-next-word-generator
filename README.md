# mlp-next-word-generator

A word-level MLP language model, in the style of Bengio et al., trained on two very different kinds of text, with Streamlit apps that generate text from a prompt.

## Try it live

- [Sherlock Holmes text generator](https://es33525assignment3-l5g2kjqbabbkm3yw5dg6je.streamlit.app/)
- [Linux kernel code generator](https://es33525assignment3-ytgpbc7ydssbpmejxrxb7q.streamlit.app/)

If an app has gone to sleep, click "Yes, get this app back up!" and give it a minute.

| Dataset | Folder | Kind of text |
|---|---|---|
| *The Adventures of Sherlock Holmes* | `Dataset_1_SherlockHolmes/` | Natural English prose |
| Linux kernel source | `Dataset_2_LinuxKernel/` | Structured C code |

## Model

The previous *k* words are embedded, concatenated and passed through a hidden layer of 1024 units, then a softmax over the vocabulary predicts the next word. For each dataset, eight variants compare:

- **Context size:** 3 or 5 words
- **Embedding size:** 32 or 64
- **Activation:** ReLU or tanh

Each Sherlock Holmes variant folder (`mlp_ctx*_emb*_*`) has its notebook, trained weights, vocabulary, training curve, a t-SNE plot of the learned embeddings and a training summary. The Linux kernel models are trained in `Dataset_2_LinuxKernel/model_training.ipynb`; their configs, vocabularies, training histories and plots are in `Dataset_2_LinuxKernel/models/`.

[COMPARISON.md](COMPARISON.md) compares how the model behaves on prose and on code.

## Text generator apps

```bash
pip install streamlit torch numpy pandas pillow
streamlit run dataset1_app.py   # Sherlock Holmes
streamlit run dataset2_app.py   # Linux kernel
```

Pick a model variant, type a few words, and the app continues the text.

The Linux kernel weights (`*_weights.pth`, about 430 MB each) aren't in the repository because of their size. Run `model_training.ipynb` to produce them before starting `dataset2_app.py`.
