# TinyToyTransformer

This is a transformer implementation of an LLM. Actually it's not large. Maybe I should say SLM (small language model) or TLM (tiny language model). It is small enough that training and inference can be done on my laptop. Each character is a token.

It is done in pytorch, and I my goal is to implement it from scratch, without using any canned transformer implementations. This means I did not use [`MultiheadAttention`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiheadAttention.html), [`MLP`](https://docs.pytorch.org/vision/main/generated/torchvision.ops.MLP.html) or [`Transformer`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Transformer.html). I did use `nn.Linear`, `nn.Embedding`, `torch.softmax`, `nn.dropout`, `nn.LayerNorm`, and `torch.optim.adam`.

## Layout

`AttentionMightBeAllYouNeed.ipynb` has the main training. `BPE.ipynb` is the beginning of a byte-pair encoding tokenizer.

## Data
This model was trained on [Wikimedia dumps](https://dumps.wikimedia.org). I don't remember exactly how I downloaded them.

## Sources Consulted

- Grant Sanderson (3blue1brown)'s videos on transformers, especially the one on [attention](https://www.youtube.com/watch?v=eMlx5fFNoYc)
- Andrej Karpathy's videos about tokenizers
- The [Attention Is All You Need](https://arxiv.org/abs/1706.03762) paper sparingly
- ChatGPT to check my implementations  were correct and suggest improvements. No AI coding agents were used.

## Performance

This model is not converging well and outputs gibberish. Example test run from `AttentionMightBeAllYouNeed.ipynb`:

``` python
predict_next_tokens(my_model, "Anarchism is a political ", 100)
```
Result:
```
'Anarchism is a political  neoen etn tntrnenhnonett  n  t h th he   e n  hhtt tthtethete ttt t tteehhthheh he h thhhththh  eeh'
```