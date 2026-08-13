import json
with open('external/rail_pantograph_research/pretrained_models_cnn_transformer_on_relabeled_data.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

code = []
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        code.append(''.join(cell['source']))
        code.append('\n# ' + '-'*50 + '\n')

with open('external/clean_extracted.py', 'w', encoding='utf-8') as f:
    f.write(''.join(code))
