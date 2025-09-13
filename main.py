from utils.ai import ask_question, load_vectorstore

def chat_loop():
    print("Chat iniciado. Digite 'sair' para encerrar.")
    while True:
        question = input("\nVocê: ")
        if question.lower() in {"sair", "tchau", "xau", "exit", "quit"}:
            print("Encerrando chat. Até mais!")
            break
        
        try:
            resposta = ask_question(question)
            print(f"Bot: {resposta}")
        except Exception as e:
            print(f"Erro ao responder: {e}")

if __name__ == "__main__":
    chat_loop()
