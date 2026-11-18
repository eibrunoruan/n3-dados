A regressão logística acerta {acuracia_logistica} dos jogos de 2024, contra {acuracia_referencia} da regra "Sempre o mandante": o ganho em acerto é pequeno, porque futebol tem muito acaso. O ganho mais claro está nas probabilidades: o log-loss cai de {log_loss_referencia} para {log_loss_logistica}. A referência usa sempre as mesmas frequências históricas do treino (mandante {freq_m}, empate {freq_e}, visitante {freq_v}); as probabilidades do modelo diferenciam melhor um jogo do outro.

"Sorteio por frequência" não tem log-loss porque sorteia uma classe e não dá probabilidades.
