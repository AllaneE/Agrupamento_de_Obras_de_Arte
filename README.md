# Agrupamento de Obras de Arte via Embedding
Projeto final da disciplina de **Aprendizado Não-Supervisionado (2026.2)**.
 
> **Pergunta norteadora:** ao representar pinturas do acervo WikiArt por embeddings visuais (DINOv2), os agrupamentos não-supervisionados se organizam principalmente pelo **estilo artístico** (Barroco, Cubismo, Impressionismo...) ou pelo **tema/gênero** (retratos, paisagens...)?
>
> **Resposta resumida:** principalmente pelo **estilo**. Nos três algoritmos testados, as métricas externas (ARI e NMI) contra o estilo foram maiores que contra o gênero. O tema aparece com força em alguns clusters menores do DBSCAN, mas não é o eixo dominante da organização.

## Integrantes
 
- Allane Emanoelle Costa de Oliveira
- Bianca Karolinne Souza Silva
- Maria Rita Lopes Silva
- Renata Rafaela do Nascimento Silva
- Thales Renan da Silva Lima

## Sumário
 
1. [O problema](#1-o-problema)
2. [Dataset](#2-dataset)
3. [Representação dos dados](#3-representação-dos-dados)
4. [Métodos comparados](#4-métodos-comparados)
5. [Resultados](#5-resultados)
6. [Limitações](#6-limitações)
7. [Como executar o notebook](#7-como-executar-o-notebook)
9. [Estrutura do repositório](#8-estrutura-do-repositório)
10. [Créditos](#9-créditos)


## 1. O problema
 
Obras de arte podem ser descritas por pelo menos dois eixos diferentes: o **estilo** (movimento ou escola, que reúne época, técnica, paleta e tratamento da forma) e o **gênero** (o tema retratado, como retrato, paisagem ou natureza-morta). Um modelo de visão treinado sem rótulos enxerga textura, cor e composição, e não recebe nenhuma dessas categorias.
 
O projeto investiga qual desses dois eixos aparece naturalmente quando agrupamos as pinturas com métodos não-supervisionados. Para isso, comparamos algoritmos de famílias diferentes (centroides, mistura de gaussianas e densidade) sobre a mesma representação dos dados e só depois, na etapa de avaliação externa e interpretação, usamos os rótulos de estilo e gênero. **Os rótulos nunca entram no ajuste dos métodos.**

## 2. Dataset
 
- **Origem e tipo:** [`huggan/wikiart`](https://huggingface.co/datasets/huggan/wikiart) (Hugging Face), com cerca de 80 mil pinturas e metadados. Montamos uma amostra própria e balanceada, em streaming, com semente `42`.
- **Amostras:** 3.200 pinturas (8 estilos × 400 obras). Obras com gênero `Unknown` foram descartadas. As imagens foram redimensionadas para no máximo 384 px.
- **Atributos:** a imagem (RGB) e 7 campos de metadados: `estilo`, `genero`, `artista` (categóricos), `larg_orig`, `alt_orig` (numéricos), `id_amostra` e `arquivo`.
- **Rótulos:** estilo (8 classes: Baroque, Realism, Impressionism, Expressionism, Cubism, Abstract Expressionism, Ukiyo-e, Pop Art) e gênero (10 classes). **Não entram no ajuste dos métodos**; são usados só na avaliação externa e na interpretação, etapas identificadas no notebook.
- **Dados por link** (grandes demais para o repositório):
  [imagens (126 MB)](https://drive.google.com/uc?id=19hXkoeG02TXyDn0N3lF_pxh8LjGEojzN) ·
  [metadados (CSV)](https://drive.google.com/uc?id=1pX36mS8NPyz0DwfwUmVIYx0Bw-9PoQlU) ·
  [embeddings (9,8 MB)](https://drive.google.com/uc?id=1QkncMAfyKLp2Upe8RqNid6q_szpmeKbk).
  O notebook baixa tudo automaticamente.

## 3. Representação dos dados
 
```
imagem → DINOv2 (768-d) → normalização L2 → UMAP (5-d) → K-Means / GMM / DBSCAN
                                                └→ t-SNE 2-d (apenas visualização)
```
 
- **DINOv2** (`facebook/dinov2-base`, treinado sem rótulos): usamos o token global da imagem, com 768 dimensões.
- **UMAP** (`n_neighbors=30`, `metric="cosine"`, `min_dist=0.0`): escolhemos 5 dimensões, a partir das quais o ganho de *trustworthiness* é desprezível (0,9521 em 5D contra 0,9541 em 15D).
- **t-SNE** não é entrada de nenhum clustering, porque distorce distâncias e densidades; serve só para colorir as partições nos gráficos.
- Os três algoritmos usam a **mesma representação** (UMAP 5D).


## 4. Métodos comparados
 
| Algoritmo | Família | Escolha dos hiperparâmetros |
|---|---|---|
| K-Means | centroides | cotovelo, Silhouette e Davies-Bouldin → **k = 4** |
| GMM | mistura de gaussianas | BIC, Silhouette e Davies-Bouldin → **n = 4** |
| DBSCAN | densidade | gráfico k-distance e grade de busca, melhor DBCV → **eps = 0,375, min_samples = 30** |
 
**Métricas internas:** Silhouette, Davies-Bouldin e DBCV. **Métricas externas:** ARI e NMI contra estilo e contra gênero.

## 5. Resultados
 
| Modelo | Clusters | Ruído | Silhouette ↑ | Davies-Bouldin ↓ | DBCV ↑ | ARI estilo | ARI gênero |
|---|---|---|---|---|---|---|---|
| K-Means (k=4) | 4 | 0% | 0,550 | 0,606 | -0,345 | 0,229 | 0,186 |
| GMM (n=4) | 4 | 0% | 0,537 | 0,624 | -0,294 | 0,222 | 0,194 |
| DBSCAN | 13 | 13,8% | 0,543 | 0,624 | 0,248 | 0,316 | 0,178 |
 
O NMI segue o mesmo padrão (estilo maior que gênero nos três modelos). A tabela completa está na seção 6.1 do notebook.
 
- **Estilo vence gênero** nos três algoritmos, mas o ARI máximo contra o estilo é 0,32: os grupos recuperam os estilos só em parte, porque estilos vizinhos (Realismo, Impressionismo, Expressionismo) se misturam.
- **K-Means e GMM** geram partições quase idênticas (ARI cruzado de 0,89) e separam quase perfeitamente o Ukiyo-e. O **DBSCAN** concorda menos com eles (0,46 e 0,44) e dá uma visão mais fina.
- **Interpretação do DBSCAN:** os clusters maiores são por estilo (C1 tem 95,7% de Ukiyo-e; C2, 51% de Expressionismo Abstrato; dois clusters de Pop Art). Alguns clusters menores parecem por tema (C11, 86% de natureza-morta; C5, 64% de paisagens; C6, 85% de pintura de gênero).
- **Ruído do DBSCAN (442 obras):** esboços a lápis ou carvão, um estudo arquitetônico e pinturas de cores fortes com composição pouco convencional, ou seja, obras de técnica ou suporte atípicos.
- **Sensibilidade aos hiperparâmetros:** no DBSCAN, aumentar o `eps` funde os clusters e o DBCV cai de 0,25 (eps 0,375) para -0,16 (eps 0,476, só 7 clusters).
- **Sensibilidade à semente:** com 10 sementes e `n_init=20`, K-Means e GMM têm ARI igual a 1,0 em relação ao modelo final.

## 6. Limitações
 
- **Amostra balanceada:** são 8 estilos escolhidos por serem visualmente diferentes, com 400 obras cada. Isso pode favorecer o estilo como eixo de organização, e o resultado vale para esta amostra.
- **Viés do DBCV:** o DBCV favorece algoritmos de densidade e foi o critério de escolha dos hiperparâmetros do DBSCAN.
- **Comparação não totalmente equivalente:** Silhouette e Davies-Bouldin do DBSCAN ignoram o ruído (13,8% das obras), enquanto K-Means e GMM classificam todas.
- **NMI e número de clusters:** o NMI tende a crescer com mais clusters, o que pode inflar a vantagem do DBSCAN (13 grupos contra 4).
- **Semente:** o teste de sensibilidade varia só a semente do clustering, com o UMAP fixo (`random_state=42`); a variabilidade da própria redução de dimensionalidade não foi medida.
- **Um único modelo de embedding** (DINOv2-base) e um único espaço reduzido (UMAP 5D) foram usados.
- **Interpretação visual:** a leitura dos clusters e do ruído se baseia em obras representativas e em composição por rótulo, sem teste estatístico formal.

## 7. Como executar o notebook
 
O notebook funciona como relatório técnico executável: contém todo o código de preparação, aplicação dos métodos e avaliação, com células Markdown explicando cada etapa e os resultados.
 
### No Google Colab
 
1. Abra o notebook no Colab (*Arquivo → Abrir notebook → GitHub* e cole a URL deste repositório).
2. Use *Ambiente de execução → Executar tudo*. **CPU é suficiente**, porque por padrão o notebook baixa os embeddings já extraídos. GPU só é necessária para regenerar os embeddings.
3. O notebook instala as dependências (`datasets`, `umap-learn`, `hdbscan`) e baixa sozinho as imagens, os metadados e os embeddings pelos links da [seção 2.5](#25-dados-por-link-por-serem-grandes-demais-para-o-repositório).
### Opções avançadas
 
- **Regenerar os embeddings do zero** (recomendado com GPU): na seção 3, comente a linha `URL_EMBEDDINGS`. O notebook extrai os vetores com o DINOv2 e salva `embeddings_dinov2.npy`.
- **Regenerar o dataset do zero:** na seção 2.1, remova as aspas triplas do bloco de código. É preciso montar o Google Drive e ajustar `DIR_DRIVE` para uma pasta da conta que está executando. Esse processo percorre e baixa muitas imagens, por isso vem comentado.
### Execução local (Jupyter)
 
O notebook usa recursos de Jupyter (`!pip`, `display`) e a importação do `google.colab` é opcional. Instale as bibliotecas:
 
```bash
pip install datasets umap-learn hdbscan gdown transformers torch scikit-learn \
            pandas numpy scipy seaborn matplotlib pillow tqdm jupyter
```
 
Em seguida, abra o notebook no Jupyter e execute as células em ordem. Os dados são baixados para `/content/dados_wikiart`, caminho padrão do Colab; em ambiente local, ajuste `DIR_DADOS` na seção 2.2 se necessário.
 
### Reprodutibilidade
 
A semente `42` é usada na amostragem, no UMAP (com `n_jobs=1`), no t-SNE, no K-Means e no GMM. O DBSCAN não usa semente (apenas a ordem dos dados pode alterar a atribuição de alguns pontos de borda).

## 8. Estrutura do repositório
 
```
.
├── README.md                                           # este arquivo
├── Agrupamento_de_Obras_de_Arte_via_Embedding.ipynb    # notebook (relatório técnico executável)
└── ProjetoFinal_AprendizadoDeMaquinaNS_compressed.pdf                              # slides da apresentação
```
 
 
## 9. Créditos
 
- Dataset: [WikiArt](https://huggingface.co/datasets/huggan/wikiart) (`huggan/wikiart`, Hugging Face).
- Embeddings: [DINOv2](https://huggingface.co/facebook/dinov2-base) (`facebook/dinov2-base`, Meta AI).
- Bibliotecas principais: scikit-learn, UMAP (`umap-learn`), `hdbscan` (índice DBCV), Hugging Face `datasets` e `transformers`.
