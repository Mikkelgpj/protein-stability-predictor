import re
import joblib, numpy as np, pandas as pd, streamlit as st, torch, esm

st.set_page_config(page_title='Protein Stability Predictor', layout='wide')
st.title('🧬 Protein Stability Predictor')
st.markdown("""
Predict the change in folding free energy (**ΔΔG**) for a single point mutation.
*Positive ΔΔG = destabilizing. Negative ΔΔG = stabilizing.*
Sequence-only model (Program C, Week 7): physicochemical Δ + sequence window + ESM-2 (8M).
""")

@st.cache_resource
def _load():
    b = joblib.load('ddg_model.joblib')
    m, alpha = esm.pretrained.esm2_t6_8M_UR50D(); m.eval()
    return b, m, alpha.get_batch_converter()
bundle, esm_model, batch_converter = _load()

@torch.no_grad()
def _embed_at(seq, pos1):
    # ESM-2 layer-N representation at 1-indexed `pos1`. BOS token sits at
    # index 0 of the token tensor, so residue `pos1` lives at token index pos1.
    seq = seq[: bundle['max_len']]
    _, _, toks = batch_converter([('p', seq)])
    rep = esm_model(toks, repr_layers=[bundle['repr_layer']])['representations'][bundle['repr_layer']]
    return rep[0, pos1].numpy().astype(np.float32)

def _window(seq, pos1):
    w   = bundle['window']; pad = bundle['pad']
    kd  = bundle['kyte_doolittle']
    ch  = set(bundle['charged']); sm = set(bundle['small'])
    padded = pad * w + seq + pad * w
    c      = (pos1 - 1) + w
    win    = padded[c - w : c + w + 1]
    nb     = win[:w] + win[w + 1:]
    real   = [a for a in nb if a in kd]
    if not real:
        return {'win_mean_hydro': np.nan, 'win_frac_charged': np.nan, 'win_frac_small': np.nan}
    return {
        'win_mean_hydro':   float(np.mean([kd[a] for a in real])),
        'win_frac_charged': sum(a in ch for a in real) / len(real),
        'win_frac_small':   sum(a in sm for a in real) / len(real),
    }

def _predict(seq, wt, pos1, mut):
    kd, vol, chg, mw = (bundle['kyte_doolittle'], bundle['volume'],
                        bundle['charge'], bundle['mw_side_chain'])
    delta = {'d_hydrophobicity': kd[mut] - kd[wt],
             'd_volume':         vol[mut] - vol[wt],
             'd_charge':         chg[mut] - chg[wt],
             'd_mw':             mw[mut]  - mw[wt]}
    wt_emb  = _embed_at(seq, pos1)
    mut_seq = seq[:pos1 - 1] + mut + seq[pos1:]
    mut_emb = _embed_at(mut_seq, pos1)
    diff    = mut_emb - wt_emb
    row = {**delta, **_window(seq, pos1),
           **{f'esm_{i}': float(diff[i]) for i in range(bundle['esm_dim'])}}
    X = pd.DataFrame([row], columns=bundle['features'])
    median = float(bundle['median'].predict(X)[0])
    lo     = float(min(bundle['q10'].predict(X)[0], bundle['q90'].predict(X)[0]))
    hi     = float(max(bundle['q10'].predict(X)[0], bundle['q90'].predict(X)[0]))
    return median, lo, hi

col1, col2 = st.columns([2, 1])
with col1:
    sequence = st.text_area(
        'Protein sequence (FASTA, single chain)', height=140,
        value=('AQVINTFDGVADYLQTYHKLPDNYITKSEAQALGWVASKGNLADVAPGKSIGGDIFSNREG'
               'KLPGKSGRTWREADINYTSGFRNSDRILYSSDWLIYKTTDHYQTFTKIR'))
with col2:
    position = st.number_input('Mutation position (1-indexed)', min_value=1, value=27, step=1)
    new_aa   = st.selectbox('New amino acid', list('ACDEFGHIKLMNPQRSTVWY'), index=0)

if st.button('Predict ΔΔG'):
    seq = ''.join(sequence.strip().upper().split())
    pos = int(position)
    if not re.fullmatch(r'[ACDEFGHIKLMNPQRSTVWY]+', seq):
        st.error('Sequence has non-standard amino-acid letters.')
    elif not (1 <= pos <= len(seq)):
        st.error(f'Position {pos} is outside the sequence (length {len(seq)}).')
    elif seq[pos - 1] == new_aa:
        st.warning(f'Position {pos} is already {new_aa} — no mutation.')
    else:
        wt = seq[pos - 1]
        with st.spinner('Embedding with ESM-2 and predicting...'):
            ddg, lo, hi = _predict(seq, wt, pos, new_aa)
        st.metric(f'Predicted ΔΔG for {wt}{pos}{new_aa}',
                  f'{ddg:+.2f} kcal/mol',
                  delta=f'[{lo:+.2f}, {hi:+.2f}]   80% interval',
                  delta_color='off')
        if   ddg >  1: msg = '🔴 Likely destabilizing — reduced folding stability.'
        elif ddg < -1: msg = '🟢 Likely stabilizing — uncommon; double-check.'
        else:          msg = '🟡 Probably tolerated — |ΔΔG| within ~1 kcal/mol of WT.'
        st.info(msg)
        st.caption('Honest protein-wise r ≈ 0.34; experimental noise ~0.5 kcal/mol. '
                   'Treat the interval as a rough guide, not a calibrated probability.')
