import json

# Chemin relatif vers le fichier de chunks
FILE_PATH = 'data/chunks/all_chunks.jsonl'

def main():
    print("Analyse des résumés de tableaux...")
    
    try:
        # Chargement sécurisé des lignes du fichier JSONL
        with open(FILE_PATH, 'r', encoding='utf-8') as f:
            chunks = [json.loads(line) for line in f]
            
        # Filtrage des éléments de type 'table'
        tables = [c for c in chunks if c.get('type') == 'table']
        
        if not tables:
            print("Aucun tableau trouvé dans le fichier.")
            return

        # Identification des tableaux rejetés (sans caption) et acceptés (avec caption)
        rejected = [c for c in tables if c.get('caption') == '']
        accepted = [c for c in tables if c.get('caption')]
        
        # Calcul du pourcentage de rejet
        pct_rejected = (len(rejected) / len(tables)) * 100
        
        print(f"{len(rejected)}/{len(tables)} résumés rejetés ({pct_rejected:.0f}%)")
        print()
        
        # Affichage des 3 premiers exemples acceptés
        print('--- 3 exemples de résumés ACCEPTÉS ---')
        for c in accepted[:3]:
            ticker = c.get('ticker', 'Inconnu')
            caption = c.get('caption', 'Aucun résumé')
            print(f"{ticker}: {caption}")
            
    except FileNotFoundError:
        print(f"Erreur : Le fichier '{FILE_PATH}' est introuvable.")
        print("Vérifie ton dossier actuel ou adapte le chemin d'accès au fichier.")

if __name__ == "__main__":
    main()