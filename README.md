# 3DModelGenerate

Aplicação Python/Streamlit para transformar imagens 2D em modelos 3D STL.

Modos: relevo 2.5D; extrusão de silhueta; reconstrução própria com profundidade relativa estimada; integração opcional de geração por IA.

## Reconstrução própria
O motor clássico combina GrabCut para segmentação, distância à borda como hipótese de volume aproximadamente convexo, luminância LAB como pista fraca de iluminação e filtragem bilateral. A superfície frontal variável é fechada por uma traseira plana e paredes laterais.

A profundidade é relativa, não métrica. Uma única imagem não revela a escala real, o verso ou cavidades. A luminância depende também da cor/material e da iluminação. Fundos simples e objetos bem separados tendem a funcionar melhor.

## Referência arquitetural
Bingeljell/image-to-3dlab foi consultado como referência de arquitetura para separar interface e motores de geração. Este repositório implementa uma heurística própria; não incorpora código, pesos ou modelos do projeto de referência.

## Requisitos e execução
Python 3.10+. Instale as dependências com pip install -r requirements.txt e execute streamlit run app/main.py. Para testes, execute pytest -q.

A geração por IA é um adaptador preparado, mas requer configurar explicitamente um backend e respeitar as licenças dos respetivos modelos/pesos.
