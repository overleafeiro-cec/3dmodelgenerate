# 3DModelGenerate

Aplicação Python/Streamlit para transformar imagens 2D em modelos 3D, com exportação STL e suporte a GLB texturizado.

## Modos de geração

1. **Relevo 2.5D** — converte tons da imagem em alturas.
2. **Extrusão de silhueta** — cria um sólido com profundidade constante a partir do contorno.
3. **Reconstrução própria** — estima uma superfície frontal de profundidade variável e fecha o modelo com traseira e paredes laterais.
4. **Geração completa por IA** — envia a imagem recortada ao servidor Hunyuan3D-2.1 e recebe uma malha 3D completa.

## Editor manual de silhueta

Nos modos que precisam de um objeto isolado, o programa cria uma seleção inicial com OpenCV GrabCut. O utilizador pode editar a máscara diretamente no canvas:
- pincel branco para acrescentar áreas à silhueta;
- pincel preto para remover áreas;
- nova deteção automática;
- limpar e desenhar uma máscara do zero.

A máscara editada é redimensionada para a resolução original. No modo de IA, é aplicada como canal alfa PNG para que o modelo receba o objeto recortado, em vez do fundo da fotografia.

## Reconstrução própria

O motor clássico combina:
- GrabCut para segmentar o objeto;
- transformada de distância como prior de volume aproximadamente convexo;
- luminância LAB como pista fraca de iluminação;
- filtro bilateral para suavizar ruído preservando contornos;
- triangulação da frente, traseira plana e paredes laterais fechadas.

A profundidade é **relativa/estimada**, não métrica. Uma única fotografia não revela escala real, verso ou cavidades. A luminância depende também da cor/material e da iluminação. Para obter uma geometria oculta mais plausível, use o motor de IA ou forneça várias vistas quando o backend as suportar.

## Motor de IA: Hunyuan3D-2.1

O projeto integra o endpoint oficial HTTP do Hunyuan3D-2.1. O servidor de IA executa separadamente do Streamlit:
- o 3DModelGenerate envia PNG RGBA em base64 para `POST /generate`;
- recebe o GLB gerado;
- guarda o GLB original para download, preservando materiais/texturas;
- converte a geometria para STL, que não preserva cor nem textura.

### Iniciar o servidor Hunyuan3D

O modelo e os pesos não são incluídos neste repositório. Siga as instruções oficiais para instalar o ambiente Hunyuan3D-2.1 e aceitar os termos da licença:

- [Repositório oficial e instalação](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)
- [API oficial](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/API_DOCUMENTATION.md)
- [Licença Tencent Hunyuan 3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE)

Depois de instalar as dependências e pesos do Hunyuan3D no ambiente separado, inicie a API oficial, por exemplo:

```bash
python api_server.py --host 127.0.0.1 --port 8081 --model_path tencent/Hunyuan3D-2.1 --subfolder hunyuan3d-dit-v2-1 --device cuda --low_vram_mode
```

O servidor documenta `GET /health` e `POST /generate`. Mantenha-o em localhost ou numa rede privada protegida: não exponha diretamente a API oficial à Internet pública sem adicionar autenticação e controlo de acesso.

**Hardware:** o README oficial indica aproximadamente 10 GB de VRAM para geração de forma, 21 GB para geração de textura e 29 GB para forma + textura. Os requisitos reais variam com GPU, resolução e configuração. Para máquinas sem GPU compatível, execute o servidor num computador/servidor GPU separado e aponte a aplicação para esse endereço privado.

Configure o endereço da API, se necessário:

```bash
# Linux/macOS
export HUNYUAN3D_API_URL=http://127.0.0.1:8081

# PowerShell
$env:HUNYUAN3D_API_URL = "http://127.0.0.1:8081"
```

Também é possível informar o URL no painel do modo de IA. Use **Testar ligação ao servidor de IA** antes de iniciar uma geração.

### Licença do modelo — atenção

Hunyuan3D-2.1 usa a Tencent Hunyuan 3D 2.1 Community License, não uma licença MIT/Apache. A licença exclui o território da União Europeia, Reino Unido e Coreia do Sul; também exige autorização adicional da Tencent para produtos/serviços acima de 1 milhão de utilizadores ativos mensais, e impõe regras sobre distribuição e uso dos outputs. Leia a licença oficial e confirme que o local e o uso pretendido são elegíveis antes de executar, oferecer ou distribuir o serviço. O utilizador é responsável pelos direitos e pelo uso dos modelos gerados.

## Instalação do 3DModelGenerate

Requer Python 3.10 ou superior.

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Executar

```bash
streamlit run app/main.py
```

## Testes

```bash
pytest -q
```

## Referência arquitetural

[Bingeljell/image-to-3dlab](https://github.com/Bingeljell/image-to-3dlab) foi consultado como referência para separar interface e motores de geração. Este repositório implementa a sua própria heurística de profundidade e um cliente HTTP para o backend Hunyuan3D; não incorpora código, pesos ou modelos do projeto de referência.
