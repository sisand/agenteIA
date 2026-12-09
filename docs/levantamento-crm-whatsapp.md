# Levantamento – CRM + WhatsApp (substituição do Mktzap)

Reunião de levantamento com a mesa de análise / triagem – 08/12/2026.
Documento de trabalho. Sem dados pessoais de clientes.

## Sistemas usados hoje
- **Vision** (DMS/CRM): fichas, passagens para financeiras, NV (negociação de venda), leads, API de valores (preços).
- **Mktzap**: WhatsApp oficial (API Meta), filas/setores, pastas, templates, campanhas.
- **GoHighLevel**: robô de IA do site ("Mininha") → envia e-mail para chatbot@.
- **Site (Fbits/Wake)**: formulários de financiamento/consórcio/simulação → e-mail.
- **Hub Alto**: integra leads do MyHonda direto no Vision.
- **Fandi**: sistema alternativo de simulação (seletor Vision | Fandi na tela "Duplicar passagem").
- Consulta de crédito: SCPC/Boa Vista (Assoc. Comercial do PR), Serasa.
- Portais das financeiras: Motrix, C6, Daycoval, PAN, Honda, Bradesco, Omni, Santander, BV, Creditas, Fontecred, HSF...
- Histórico: já usaram a **Lídia** (MyHonda → WhatsApp), mas não integrava ao Vision e leads se perdiam.

## Volumes
- Triagem WhatsApp: ~200/dia (mais após fim de semana/feriado).
- E-mails do site (robô + formulários): 80–90/dia, cadastrados manualmente no Vision (maior dor).
- Vendas Curitiba: 2.233 conversas abertas (não finalizadas), algumas desde outubro.

## Fluxo 1 – Mesa de crédito
1. Vendedor envia ficha no Vision + condições pelo "Chat com vendedor" (ex.: 48x, sem CNH, sem entrada, "pode levar a Fandi").
2. Mesa consulta CPF no SCPC (copiar/colar).
3. "Duplicar passagem": simula todas as financeiras (valor, entrada, parcelas, retorno).
4. Cria uma passagem por financeira escolhida; status "Rascunho mesa" → "Aguardando Retorno Financeira".
5. Digita a ficha no portal de cada financeira (manual).
Dores: consulta manual, passagens uma a uma, redigitação em cada portal, status manual.

## Fluxo 2 – Triagem WhatsApp
- Robô (menu) pergunta assunto: venda de motos, oficina, peças, acessórios, seguro; simula financiamento com preços da API do Vision; pergunta a loja.
- Cliente que não escolhe loja / não segue menu cai na **Triagem** (vendedor não vê). Robô espera 5 min.
- Mesa (gestores) lê um por um, pergunta a loja (mensagem digitada), transfere ao setor.
- Cores: amarelo = no robô; vermelho = precisa humano; verde = respondido/aguardando; azul+relógio = agendado.
- Contador da aba mostra só os vermelhos.
- Filtros: Todos, Em atendimento, Novos, Lidos, Automático, Não responde, Fora do SLA, Agendados.

## Fluxo 3 – Origens de leads
| Origem | Chegada | Vision |
|---|---|---|
| Meta (Instagram/Facebook) | Mktzap | só se virar NV |
| Site – robô IA (GoHighLevel) | e-mail (nome, CPF, telefone, status, loja, resumo) | manual |
| Site – formulário da moto | e-mail | manual |
| Site – botão WhatsApp | Mktzap | – |
| MyHonda | Hub Alto | automático |

## Fluxo 4 – Lead do site → vendedor (deduplicação manual)
1. Lê e-mail. 2. Busca telefone no Mktzap. 3. Busca NV no Vision (Gestão Fluxo de Loja).
4. Se há NV recente (mesmo telefone, mesmo que outro nome) → não cadastra. Senão cadastra lead (origem/canal "Site").
5. Vendedor liga ou chama no WhatsApp.

## Fluxo 5 – Contato ativo (Mktzap)
- Número de origem (padrão: fixo "Cabral Motor Honda"), template aprovado, variáveis.
- Card travado até cliente responder (janela 24h conta da última msg do **cliente**).
- Vendedor precisa se marcar **responsável**, senão a resposta abre card novo na triagem.
- Números (todos API Meta): fixo, celular, consórcio, vendas, um por loja para campanhas.
- Histórico: fixo foi instável no início.

## Estrutura do Mktzap
- **Setores** (16–18): Triagem, Área não atendida, Vendas CTBA/COL/SJP, Clientes F..., Fraude, Boletos, Mesa, Spam, Seguros, Acessórios CTBA, Oficina CTBA, Chat/Ligue-me, Consórcio, Financeiro, SSI/TSI...
- **Pastas / status** (config de 2017, classificação positivo/negativo vazia, cores sem critério):
  - Classifica: Sem status, Em negociação, Enviar ficha, Pré-reserva, Consórcio, Consórcio ativo, Entrega de moto, Recuperação, Cliente novo, Clientes não respondem, Mensagem não entregue, Move Brasil.
  - Finaliza: Desistiu da compra, Não responde, Engano, Venda efetivada, NV do vendedor, Pesquisando apenas, Área não atendida, Ficha recusada.
- "NV do vendedor" = finaliza conversa quando NV foi criada no Vision (única ponte, manual).
- Perfis: Gestor (tudo) e Operador (setores liberados). Usuários ativos/inativos.
- Regras: tempo sem interação, autoatribuir, triagem, status por setor, campos obrigatórios, HSM ao finalizar.
- Controle de mídia (áudio/vídeo), respostas prontas (busca por #), agendamento, campanhas por planilha, cadastro de templates (marketing/utility/autenticação).
- Card: protocolo por atendimento, histórico por telefone, campos configuráveis (CPF, nome, modelo, chassi, placa, observações), painel "Cosmos CRM" (não integrado ao Vision).
- Mensagens não podem ser apagadas/editadas.
- Erros da Meta: "experimento" e "optou por não entregar" (marketing). SMS: baixo valor.

## Distribuição – hoje x desejado
Hoje: quem pegar primeiro na fila da loja; rodízio nativo mistura todos os departamentos; mesa se coloca como responsável para "esconder" cliente e depois troca para o vendedor da carteira; pedido de vendedor por nome é transferido à mão; sem alerta quando vendedor não responde (ex.: 1ª resposta 9–10h).

Desejado (prioridade):
1. Carteira: cliente com vendedor (NV ativa, compra anterior) vai direto a ele.
2. Pedido explícito ("quero falar com a Jéssica") → transferência automática.
3. Rodízio por setor/loja, só vendedores de motos, respeitando ausência.
4. SLA de 1ª resposta com alerta e redistribuição.
5. Transferência para pessoa em uma ação (sem gambiarra de visibilidade).

## Desejos da equipe
- IA conversacional (não só menu): tira dúvidas, triagem, entrega lead "mastigado", vende se possível.
- Transcrição de áudio no atendimento (obrigatório desde o início).
- Agendamento que envia template automaticamente se a janela de 24h fechou.
- Ficha pelo WhatsApp: WhatsApp Flows / link de formulário + IA lendo documentos (CNH, RG, comprovante) + botão "enviar ficha ao Vision".
- Leitura dos leads MyHonda por conta própria (sem Hub Alto).
- Apagar/editar mensagem enviada dentro do prazo.

## Princípios
- Todo lead vira registro no CRM automaticamente.
- Atendimento só por números da empresa (nunca WhatsApp pessoal do vendedor).
- Integração com Vision obrigatória.
- Cadastro preenchido automaticamente (cadastro manual não é usado).

## Fases (rascunho)
1. **Atender**: WhatsApp multi-número, filas/setores, triagem, transferência, responsável, templates/janela 24h, respostas prontas, agendamento, transcrição de áudio, perfis.
2. **Integrar**: leads MyHonda/site/GoHighLevel/Meta, deduplicação, NV no Vision, roteamento por carteira e rodízio.
3. **IA**: IA conversacional, transferência por nome, resumo, ficha via Flows + OCR, agendamento inteligente.
4. **Gerir**: funil/kanban, motivos de perda, campanhas a partir do CRM, SLA/alertas, relatórios/dashboard.

## Perguntas em aberto
- Vision tem API para criar lead/NV? (Hub Alto usa qual caminho?)
- GoHighLevel: acesso admin/webhook? Site Fbits: webhook?
- Como chega o retorno das financeiras? Fandi envia proposta direto?
- Nº de vendedores por loja, escala/folga, SLA aceitável.
- Etapas e validade da NV; o que é "Move Brasil", "Área não atendida", setores Fraude/Boletos/Mesa.
- Custo Meta atual; frequência e público de campanhas.

## Próximo passo
Navegar no Mktzap (login de gestor, somente leitura) para levantar setores, usuários, status, relatórios e volumes.
