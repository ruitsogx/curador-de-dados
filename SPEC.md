Quero construir uma aplicação local em Python com interface gráfica (ex.: Streamlit) para ingestão, limpeza auditada e consulta de dados em banco local, projetada para lidar com bases reais e sensíveis.

### Regra Inegociável de Privacidade
- Nenhum dado real ou amostra de linhas pode ser enviado para APIs de IA públicas. Todo o processamento, detecção, limpeza e armazenamento deve rodar 100% localmente na minha máquina.

### Fluxo da Aplicação (Passo a Passo)

1. Upload e Diagnóstico Automático do Arquivo
   - Permitir o upload de qualquer base tabular (CSV, TXT, XLSX).
   - Detectar automaticamente o formato sem depender de IA:
     - Encoding (ex.: UTF-8, Latin-1/Windows-1252 usando `chardet` ou `charset-normalizer`);
     - Separador/delimitador (ex.: `,`, `;`, `\t`, `|` usando `csv.Sniffer` ou heurística de frequência);
     - Linha de cabeçalho e possíveis inconsistências de colunas.

2. Escolha Interativa do Modo de Leitura
   - Com base no diagnóstico, apresentar **3 opções/perfis de leitura** na interface (ex.: Leitura Automática Detectada, Leitura Tolerante/Ignorando Linhas Quebradas, Leitura com Configuração Manual de separador/encoding).
   - O usuário escolhe uma das opções antes de avançar.

3. Análise de Limpeza com Validação Humana (Human-in-the-Loop)
   - Antes de modificar qualquer dado, analisar a base e exibir uma tela de diagnóstico contendo:
     - Total de linhas e colunas lidas;
     - Resumo dos problemas encontrados (duplicatas, valores nulos, espaços extras, textos em formato de moeda/número, datas inconsistentes);
     - Quantos registros serão afetados por cada regra de limpeza;
     - **O script/código Python exato** (ou plano de transformação auditável) que será executado para limpar os dados.
   - Exibir um botão claro de confirmação ("Aprovar e Executar Limpeza" / "Cancelar ou Ajustar"). Nada é alterado sem a aprovação explícita do usuário.

4. Carga em Banco de Dados Local
   - Após a aprovação, executar a limpeza e salvar os dados tratados em um banco **SQLite** local de forma organizada:
     - Inferência adequada de tipos de coluna;
     - Criação segura da tabela (permitir definir o nome da tabela);
     - Boas práticas de integridade (`PRAGMA foreign_keys = ON;`, transações atômicas com `with conn:` e opção clara entre substituir a tabela ou atualizar sem duplicar registros).

5. Área Visual Principal e Espaço de Consultas (Query Workspace)
   - Após a carga, exibir uma tela ampla e limpa contendo:
     - Pré-visualização paginada dos dados já limpos e resumo estatístico básico (tipos, nulos restantes, contagem);
     - Um **editor de consultas SQL** dedicado (rodando localmente sobre o SQLite) onde eu possa digitar queries, executar e visualizar o resultado em tabela, com opção de baixar o resultado em CSV.

### O que você deve me entregar primeiro
- Não escreva o sistema inteiro de uma vez. Comece propondo:
  1. A arquitetura de pastas e módulos (ex.: `detector.py`, `cleaner.py`, `database.py`, `app.py`);
  2. As bibliotecas Python necessárias (`requirements.txt`);
  3. Como cada etapa garante privacidade local e segurança na execução do SQL.
