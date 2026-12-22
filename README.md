# 3DModelGenerate

Aplicação Python/Streamlit para converter fotografias em modelos 3D. O projeto mantém motores opcionais e independentes; esta documentação separa claramente o fluxo clássico sem IA do backend generativo opcional.

## Motores de reconstrução

### 1. Uma fotografia — heurísticas clássicas
- Relevo 2.5D por heightmap.
- Extrusão de silhueta.
- Profundidade relativa com contraste local, remoção parcial de variações lentas de iluminação, filtro bilateral e realce de detalhes.
- Modelagem facial frontal com detecção inicial de rosto/olhos por cascatas Haar clássicas do OpenCV (sem redes neurais), cinco pontos manuais ao lado da prévia e volumes anatômicos ajustados aos marcadores.
- Malha de profundidade otimizada para resoluções maiores: bordas detectadas por vizinhança, preservando o contorno completo da máscara sem ordenar todas as arestas dos triângulos.
- Editor manual de máscara para isolar o objeto ou a cabeça.

Uma imagem única não contém informação suficiente para recuperar de forma inequívoca o verso, cavidades e dimensões reais. O modo de objeto produz uma maquete com hipóteses geométricas. O modo facial gera um busto/relevo 2,5D frontal: não é uma cabeça completa nem uma digitalização métrica. Os pontos faciais são ajustados pelo utilizador e não dependem de redes neurais ou de um gerador de IA.

**Como usar o modo facial**
1. Escolha **Rosto humano (guiado, sem IA)** e carregue uma fotografia frontal, nítida e bem iluminada.
2. Delimite a região da imagem usando os intervalos X e Y antes de gerar a silhueta; prefira recortar apenas a cabeça se o enquadramento incluir muito pescoço ou tronco.
3. Na máscara, mantenha cabeça e orelhas; use o pincel para adicionar/apagar e clique em **Salvar edição da silhueta**.
4. O localizador Haar tenta encontrar o rosto frontal e os olhos automaticamente; nariz, boca e queixo são estimados pela caixa facial. A fotografia com marcadores fica ao lado do painel. Use **Detectar rosto novamente** quando necessário e ajuste os controles X/Y (0–100%) para corrigir qualquer posição incorreta.
5. Regule a profundidade máxima e os detalhes fotográficos, depois gere e descarregue STL.

Para maior semelhança, prefira rosto quase frontal, expressão neutra, sem cabelo cobrindo olhos/nariz/boca, sem filtros e sem sombras duras. O relevo facial reconstrói a face visível; não inventa informação fiável para a parte de trás ou para o perfil oculto.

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

#### Remoção de fundo e máscaras individuais
- Ao carregar a pilha de fotos, cada imagem recebe uma máscara inicial independente por GrabCut (visão computacional clássica, sem rede neural).
- Use o seletor **Fotografia para revisar** para percorrer todas as vistas. Em cada uma, o pincel branco adiciona o objeto e o preto remove o fundo. Também é possível recalcular ou limpar a máscara daquela foto.
- O processamento inicial de GrabCut reduz temporariamente fotos grandes para no máximo 1600 px no lado maior e amplia a máscara novamente para o tamanho original.
- As máscaras são gravadas em PNG em uma pasta própria, seguindo o padrão exigido pelo COLMAP: para `images/view_0001.jpg`, a máscara é `masks/view_0001.jpg.png`. Branco é primeiro plano e preto é região excluída. O parâmetro `--mask_path` aplica máscaras por imagem na reconstrução automática.
- Antes da reconstrução densa, os pixels fora da máscara são substituídos por um fundo cinza neutro. Isso reduz textura do ambiente na etapa PatchMatch; o caminho de máscaras também é encaminhado à fusão estéreo. O resultado é mais isolado, mas contornos muito finos, transparências, reflexos e máscaras imprecisas ainda podem deixar artefatos. Revise cada vista antes de executar.



Referências oficiais: [COLMAP CLI](https://colmap.github.io/cli.html), [tutorial de reconstrução](https://colmap.github.io/tutorial.html), [formato de saída e atlas de textura](https://colmap.github.io/format.html), [FAQ de GPU/CUDA](https://colmap.github.io/faq.html).

### 3. Geração por IA — opcional
O backend Hunyuan3D-2.1 continua disponível como opção independente. O servidor e os pesos não são instalados automaticamente. Consulte a [licença oficial](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE) e as condições territoriais/comerciais antes de usar.

### 4. Hunyuan3D-2mini-Turbo — CPU (experimental)
O aplicativo também pode enviar imagens para o adaptador HTTP local do pacote Hunyuan3D Mini CPU. Esse backend usa ONNX Runtime com CPUExecutionProvider, gera geometria GLB sem texturas PBR e foi preparado para execução sequencial em máquinas com pouca memória. O modo Mini usa por padrão http://127.0.0.1:8082; inicie o serviço com Run-Mini-API.ps1 no pacote Mini. O serviço e os pesos são instalados separadamente e não são incluídos no repositório do 3DModelGenerate. Em computadores com 4 GB de RAM, o uso de arquivo de paginação pode ser extremamente lento e não garante que a geração termine.

## Editor manual de silhueta
Nos modos de imagem única, escolha primeiro uma região de interesse por meio dos intervalos X/Y; a seleção automática e o pincel ficam limitados a essa região. GrabCut fornece uma seleção inicial que pode ser corrigida com pincel branco (adicionar) e preto (apagar). Depois de pintar, clique em **Salvar edição da silhueta** antes de gerar o modelo.

As pinceladas do `streamlit-drawable-canvas` são uma camada transparente separada da imagem de fundo. O editor aplica somente os pixels pintados sobre a máscara salva, preservando a seleção preexistente. No modo multi-vista, salve individualmente cada máscara antes de trocar de fotografia ou iniciar a reconstrução.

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

**Windows PowerShell**
```powershell
$env:COLMAP_EXECUTABLE = "C:\Program Files\COLMAP\COLMAP.bat"
python -m streamlit run app\main.py
```

Para manter a variável nas próximas sessões do Windows:
```powershell
[Environment]::SetEnvironmentVariable("COLMAP_EXECUTABLE", "C:\Program Files\COLMAP\COLMAP.bat", "User")
```

**Linux/macOS**
```bash
export COLMAP_EXECUTABLE=/caminho/para/colmap
python -m streamlit run app/main.py
```

A resolução de profundidade e a resolução facial chegam a 768 px no lado maior. A malha preserva a proporção da área segmentada; resoluções altas usam mais memória e tempo de processamento. Em computadores com pouca memória, comece com 256–384 px.

## Testes
```bash
pytest -q
```

## Exportação
- STL: geometria triangular, sem cor/textura.
- PLY: pode guardar cores por vértice da fotogrametria.
- GLB: disponível no backend Hunyuan3D quando o servidor de IA devolve esse formato.
