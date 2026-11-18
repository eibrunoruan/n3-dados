from dataclasses import dataclass

from app.models.conteudo import ler_conteudo


@dataclass
class DadosNegocio:
    contexto: str
    beneficiados: str
    pergunta: str
    limites: str


def dados_da_pagina() -> DadosNegocio:
    return DadosNegocio(
        contexto=ler_conteudo("negocio_contexto"),
        beneficiados=ler_conteudo("negocio_beneficiados"),
        pergunta=ler_conteudo("negocio_pergunta"),
        limites=ler_conteudo("negocio_limites"),
    )
