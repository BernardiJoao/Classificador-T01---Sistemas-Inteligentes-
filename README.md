# Classificador de Triagem de Vítimas (T01)

Comparação entre **árvores de decisão (CART)** e **redes neurais (MLP)** para classificar vítimas de acidentes em quatro categorias de triagem, a partir de sinais vitais e lesões. Projeto desenvolvido para a disciplina de Sistemas Inteligentes (UTFPR).

> ⚠️ Os dados são sintéticos. Este projeto tem fins acadêmicos e **não deve ser usado em decisões clínicas**.

## O problema

| Classe | Triagem  |
|:------:|----------|
| 0      | Verde    |
| 1      | Amarelo  |
| 2      | Vermelho |
| 3      | Preto    |

Cada vítima é descrita por 10 atributos:

| Atributo | Descrição                   |
|----------|-----------------------------|
| `idade`  | Idade (anos)                |
| `fc`     | Frequência cardíaca         |
| `fr`     | Frequência respiratória     |
| `pas`    | Pressão arterial sistólica  |
| `spo2`   | Saturação de oxigênio (%)   |
| `temp`   | Temperatura corporal (°C)   |
| `pr`     | Pulso radial (0 ou 1)       |
| `sg`     | Nível de sangramento (0 a 3)|
| `fx`     | Fratura (0 ou 1)            |
| `queim`  | Nível de queimadura (0 a 3) |

## Metodologia

1. Geração de 10.000 vítimas para treino e validação (ruído de 5%, semente 42).
2. Validação cruzada estratificada com 10 *folds*, usando F1 macro.
3. Três configurações de cada algoritmo: **U** (subajustada), **E** (intermediária) e **O** (sobreajustada).
4. Escolha da melhor configuração pela validação cruzada e retreino com todos os dados.
5. Teste cego com 1.300 vítimas novas (semente 999).

## Configurações testadas

| CART               | U    | E       | O    |
|--------------------|------|---------|------|
| `max_depth`        | 2    | 8       | None |
| `min_samples_leaf` | 100  | 15      | 1    |
| `criterion`        | gini | entropy | gini |

| MLP                    | U     | E        | O             |
|------------------------|-------|----------|---------------|
| Camadas ocultas        | (3,)  | (32, 16) | (128, 64, 32) |
| Ativação               | tanh  | relu     | relu          |
| *Solver*               | sgd   | adam     | adam          |
| Taxa de aprendizado    | 0,001 | 0,005    | 0,01          |
| Iterações máximas      | 60    | 300      | 500           |
| Regularização L2       | 0,0001| 0,0001   | 0             |

Nas redes neurais, os atributos são padronizados com `StandardScaler`.

## Resultados

### Validação cruzada (F1 macro)

| Modelo | Treino    | Validação     |
|--------|-----------|---------------|
| CART U | 0,794     | 0,792         |
| CART E | 0,939     | **0,937**     |
| CART O | 1,000     | 0,883         |
| MLP U  | 0,819     | 0,818         |
| MLP E  | 0,952     | **0,941**     |
| MLP O  | 0,967     | 0,926         |

### Teste cego (1.300 vítimas)

| Métrica          | CART (E) | MLP (E)   |
|------------------|----------|-----------|
| Precisão (macro) | 0,937    | **0,951** |
| *Recall* (macro) | 0,937    | **0,951** |
| F1 (macro)       | 0,936    | **0,951** |
| Acurácia         | 0,936    | **0,951** |

A rede neural teve o melhor desempenho. Nos dois modelos, todos os erros ocorreram entre classes vizinhas.

O relatório completo, com desvios e matrizes de confusão, está em [`Tabela do Classificador.pdf`](Tabela%20do%20Classificador.pdf).

## Estrutura

```
.
├── classificador_(t01).py       # Treinamento, avaliação e teste cego
├── gerar_dados_vitimas.py       # Gerador de dados sintéticos (Prof. Tacla)
├── melhor_cart.joblib           # Melhor árvore de decisão treinada
├── melhor_rn.joblib             # Melhor rede neural (inclui a padronização)
├── requirements.txt             # Dependências
└── Tabela do Classificador.pdf  # Relatório de resultados
```

## Como executar

É necessário ter o Python 3 instalado.

```bash
git clone https://github.com/SEU_USUARIO/NOME_DO_REPOSITORIO.git
cd NOME_DO_REPOSITORIO
pip install -r requirements.txt
python "classificador_(t01).py"
```

O script exibe as tabelas no terminal, gera os arquivos CSV dos dados e salva os dois melhores modelos. Feche as janelas de histograma para a execução continuar. Pequenas variações nos resultados podem ocorrer entre ambientes.

## Usando um modelo treinado

```python
import joblib
import pandas as pd

modelo = joblib.load("melhor_rn.joblib")

vitima = pd.DataFrame([{
    "idade": 35, "fc": 130, "fr": 30, "pas": 80, "spo2": 80,
    "temp": 39.0, "pr": 1, "sg": 2, "fx": 1, "queim": 1,
}])

print(modelo.predict(vitima))  # 0 = verde, 1 = amarelo, 2 = vermelho, 3 = preto
```

## Autor

- João Vitor Bernardi

## Créditos

O gerador de dados sintéticos foi fornecido pelo Prof. Tacla.
