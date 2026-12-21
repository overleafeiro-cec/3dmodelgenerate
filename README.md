# 3DModelGenerate

Aplicação Python/Streamlit para converter fotografias em modelos 3D. O projeto mantém motores opcionais e independentes; esta documentação separa claramente o fluxo clássico sem IA do backend generativo opcional.

## Motores de reconstrução

### 1. Uma fotografia — heurísticas clássicas
- Relevo 2.5D por heightmap.
- Extrusão de silhueta.
- Profundidade relativa estimada a partir de contorno, distância à borda e luminância.
- Editor manual de máscara.

Uma imagem única não contém informação suficiente para recuperar de forma inequívoca o verso, cavidades e dimensões reais. O modo de profundidade própria produz uma maquete com hipóteses geométricas, não uma digitalização métrica.

### 2. Várias fotografias — fotogrametria sem IA
O modo multi-vista usa [COLMAP](https://colmap.github.io/) com características SIFT clássicas, Structure-from-Motion (estimativa das câmaras e pontos esparsos), Multi-View Stereo / PatchMatch e Poisson meshing. Não escolhe descritores neurais, calibração aprendida nem modelos generativos.

O resultado é uma malha densa reconstruída a partir das correspondências reais entre fotografias. A escala absoluta não pode ser inferida apenas pelas imagens; o programa normaliza a maior dimensão para o valor em milímetros indicado pelo utilizador.

**Captura recomendada**
- 20–80 fotos do mesmo objeto, com bastante sobreposição entre vistas.
- Cada região do objeto deve aparecer em pelo menos 3 fotografias.
- Circule o objeto com a câmara e fotografe diferentes alturas e ângulos; não basta girar a câmara no mesmo ponto.
- Mantenha distância, foco e iluminação relativamente estáveis.
- Use luz difusa e objetos mate; vidro, superfícies espelhadas, pretas sem textura ou móveis são difíceis.
- Evite pessoas/objetos em movimento e fundos que mudem entre as fotos.

**Requisitos do COLMAP**
1. Instale uma versão recente do COLMAP e garanta que o executável `colmap` esteja no PATH.
2. Para reconstrução densa, use uma build com CUDA compatível. A documentação do COLMAP indica que, sem CUDA, a funcionalidade densa não fica disponível; extração e matching esparsos podem funcionar em CPU, mas são muito mais lentos.
3. Na aplicação, escolha **Várias fotografias (fotogrametria sem IA)**, carregue as fotos, selecione qualidade e execute.
4. A aplicação gera STL e PLY em milímetros. Também tenta executar `mesh_texturer` para criar um pacote ZIP com `mesh.ply` e `texture.png`, projetando as fotografias reais sobre a superfície. O pacote texturizado mantém as coordenadas arbitrárias da fotogrametria; o STL separado já está normalizado para a dimensão indicada e não contém texturas.

Referências oficiais: [COLMAP CLI](https://colmap.github.io/cli.html), [tutorial de reconstrução](https://colmap.github.io/tutorial.html), [formato de saída e atlas de textura](https://colmap.github.io/format.html), [FAQ de GPU/CUDA](https://colmap.github.io/faq.html).

### 3. Geração por IA — opcional
O backend Hunyuan3D-2.1 continua disponível como opção independente. O servidor e os pesos não são instalados automaticamente. Consulte a [licença oficial](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE) e as condições territoriais/comerciais antes de usar.

## Editor manual de silhueta
Nos modos de imagem única, GrabCut fornece uma seleção inicial que pode ser corrigida com pincel branco (adicionar) e preto (apagar).

## Instalação
Requer Python 3.10 ou superior. Instale as dependências:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/main.py
```

O COLMAP é uma aplicação externa e não é instalado pelo pip. Pode ser indicada a localização do executável no painel. Para definir por variável de ambiente:
```bash
export COLMAP_EXECUTABLE=/caminho/para/colmap
```

## Testes
```bash
pytest -q
```

## Exportação
- STL: geometria triangular, sem cor/textura.
- PLY: pode guardar cores por vértice da fotogrametria.
- GLB: disponível no backend Hunyuan3D quando o servidor de IA devolve esse formato.
