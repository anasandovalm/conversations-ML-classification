import pandas as pd
import os
from pathlib import Path
from datetime import datetime
import json
from supabase import create_client  # import create_client module directly from the database in supabase


# Drive + audit-log helpers -> download_current_state_from_drive, load_audit_log,
# save_audit_log, and apply_audit_log all live in retrain_top3_models.py so both
# scripts share exactly the same logic, never two drifting copies of it
from retrain_top3_models import (
    evaluate_model, download_current_state_from_drive,
)

required_messages_csv_path = Path("required_messages.csv")

# SUPABASE KEYS AND CONNECTIONS -> database
SUPABASE_API_KEY = os.getenv("SUPABASE_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
supabase_client = create_client(
    supabase_key=SUPABASE_API_KEY,
    supabase_url=SUPABASE_URL
)

corrections = [

    # # 292a7332-cdc1-4db1-8e66-91908f1a66b9 -> de tracking a gral
    # {"id": "292a7332-cdc1-4db1-8e66-91908f1a66b9", "estado_en_momento": "gral"},
    # # 64c4f35b-2d63-4e00-bccb-528035252de7 -> de tracking a gral
    # {"id": "64c4f35b-2d63-4e00-bccb-528035252de7", "estado_en_momento": "gral"},
    # # 510b6457-e5c8-4d48-b753-678085b25fb7 -> de tracking a gral
    # {"id": "510b6457-e5c8-4d48-b753-678085b25fb7", "estado_en_momento": "gral"},
    # # f9ff266d-dfb9-4f69-a08e-c8fa98e99ffb -> de tracking a gral
    # {"id": "f9ff266d-dfb9-4f69-a08e-c8fa98e99ffb", "estado_en_momento": "gral"},
    # # !!! tracking baja de 29 a 25 valores
    # {"id": "d69e92c9-fa70-4a34-9a27-5ec36cdf29cb", "estado_en_momento": "gral"}, # era executive antes
    # {"id": "8fa38a05-dd8d-4d40-bd76-4672a14d66d2", "estado_en_momento": "tracking"}, # era executive antes
    #
    #
    # # 3cc25286-6669-4add-bf0d-6f6c7d842013 -> de executive a gral
    # {"id": "3cc25286-6669-4add-bf0d-6f6c7d842013", "estado_en_momento": "gral"}, # era executive antes
    # # e55c7ade-8b76-4e4e-ba90-003912837a00 -> de executive a gral
    # {"id": "e55c7ade-8b76-4e4e-ba90-003912837a00", "estado_en_momento": "gral"}, # era executive antes
    #
    # # 3fc50c90-bbcd-42bd-b01c-b8b3d6f493ae -> de executive a gral
    # {"id": "3fc50c90-bbcd-42bd-b01c-b8b3d6f493ae", "estado_en_momento": "gral"},  # era executive antes
    # # c1c36403-84c6-4818-b18f-53e471bc4acd -> de executive a gral
    # {"id": "c1c36403-84c6-4818-b18f-53e471bc4acd", "estado_en_momento": "gral"},  # era executive antes
    # # 78dd74ed-a7bc-4f5e-a933-a812a681c318 -> de executive a gral
    # {"id": "78dd74ed-a7bc-4f5e-a933-a812a681c318", "estado_en_momento": "gral"},  # era executive antes
    #
    # # e9f7fe03-8a15-4588-810b-06d255f838ed -> de executive a gral
    # {"id": "e9f7fe03-8a15-4588-810b-06d255f838ed", "estado_en_momento": "gral"},  # era executive antes
    # # a1449b6d-ad5d-4ade-8c15-bf02b95d2c15 -> de executive a gral
    # {"id": "a1449b6d-ad5d-4ade-8c15-bf02b95d2c15", "estado_en_momento": "gral"},  # era executive antes
    # # f83eb68b-1a0c-44bb-bc86-f310f910ecd6 -> de executive a gral
    # {"id": "f83eb68b-1a0c-44bb-bc86-f310f910ecd6", "estado_en_momento": "gral"},  # era executive antes
    # # b16d429b-81a9-4977-a5f7-4e01ab3f1ffe -> de executive a gral
    # {"id": "b16d429b-81a9-4977-a5f7-4e01ab3f1ffe", "estado_en_momento": "gral"},  # era executive antes
    # # 0cd6b882-a8f8-4527-b525-5168b585fd2f -> de executive a tracking
    # {"id": "0cd6b882-a8f8-4527-b525-5168b585fd2f", "estado_en_momento": "tracking"},  # era executive antes
    # # c8bc8073-a4e5-4f04-a4bb-07fccb6232e4 -> de executive a gral
    # {"id": "c8bc8073-a4e5-4f04-a4bb-07fccb6232e4", "estado_en_momento": "gral"},  # era executive antes
    #
    # # 4ee984a6-a7ae-4c05-98e6-296a9c64d29a -> de executive a tracking
    # {"id": "4ee984a6-a7ae-4c05-98e6-296a9c64d29a", "estado_en_momento": "tracking"},  # era executive antes
    # # 3ed8b89f-a835-4c3f-9dff-4f64ba6be6d4 -> de executive a gral
    # {"id": "3ed8b89f-a835-4c3f-9dff-4f64ba6be6d4", "estado_en_momento": "gral"},  # era executive antes
    # # 74f81590-2498-4cad-90b0-eb1226f3b5a0 -> de executive a gral
    # {"id": "74f81590-2498-4cad-90b0-eb1226f3b5a0", "estado_en_momento": "gral"},  # era executive antes
    # # 13f7729a-b228-4621-92f8-57a4ca9b40a1 -> de executive a gral
    # {"id": "13f7729a-b228-4621-92f8-57a4ca9b40a1", "estado_en_momento": "gral"},  # era executive antes
    # # d7b9dcf4-453f-4640-9b81-7141e993d18c -> de executive a gral
    # {"id": "d7b9dcf4-453f-4640-9b81-7141e993d18c", "estado_en_momento": "gral"},  # era executive antes
    #
    # # 6c011f60-a554-48ed-9ffd-6dd3233cda4b -> de executive a gral
    # {"id": "6c011f60-a554-48ed-9ffd-6dd3233cda4b", "estado_en_momento": "gral"},  # era executive antes
    # # 61fef161-f8f0-4093-b420-4bcc792c5b8c -> de executive a gral
    # {"id": "61fef161-f8f0-4093-b420-4bcc792c5b8c", "estado_en_momento": "gral"},  # era executive antes
    # # 1a1d8fc4-49b8-46c6-9b57-26d716221d2e -> de executive a gral
    # {"id": "1a1d8fc4-49b8-46c6-9b57-26d716221d2e", "estado_en_momento": "gral"},  # era executive antes
    # # 7f5bdd42-b375-4cee-a839-a6b68aef843a -> de executive a gral
    # {"id": "7f5bdd42-b375-4cee-a839-a6b68aef843a", "estado_en_momento": "gral"},  # era executive antes
    # # 0378262d-bed0-4732-9418-a7c17b2c1b0a -> de executive a tracking
    # {"id": "0378262d-bed0-4732-9418-a7c17b2c1b0a", "estado_en_momento": "tracking"},  # era executive antes
    # # 3b514b94-a81e-41d9-805f-82e7a959ccce -> de executive a gral
    # {"id": "3b514b94-a81e-41d9-805f-82e7a959ccce", "estado_en_momento": "gral"},  # era executive antes
    # # 07de82da-2210-4947-af25-a9eb38e4a911 -> de executive a tracking
    # {"id": "07de82da-2210-4947-af25-a9eb38e4a911", "estado_en_momento": "tracking"},  # era executive antes
    # # 77443764-0159-4182-a5fe-5801db73b686 -> de executive a gral
    # {"id": "77443764-0159-4182-a5fe-5801db73b686", "estado_en_momento": "gral"},  # era executive antes
    # # d2cae2c7-7dc6-41db-a91b-df6f4ba18924 -> de executive a gral
    # {"id": "d2cae2c7-7dc6-41db-a91b-df6f4ba18924", "estado_en_momento": "gral"},  # era executive antes
    # # 5d552c6e-8eeb-456d-a4b3-e82a46c770f3 -> de executive a gral
    # {"id": "5d552c6e-8eeb-456d-a4b3-e82a46c770f3", "estado_en_momento": "gral"},  # era executive antes
    # # 259dedb2-e3e8-4050-ae56-2fa734318dbe -> de executive a gral
    # {"id": "259dedb2-e3e8-4050-ae56-2fa734318dbe", "estado_en_momento": "gral"},  # era executive antes
    # # e88c8c32-9886-47c8-865a-00ca0ef16cda -> de executive a tracking
    # {"id": "e88c8c32-9886-47c8-865a-00ca0ef16cda", "estado_en_momento": "tracking"},  # era executive antes
    # # 08a593c9-7d47-4c89-9d32-8b9b8b16520c -> de executive a gral
    # {"id": "08a593c9-7d47-4c89-9d32-8b9b8b16520c", "estado_en_momento": "gral"},  # era executive antes
    # # 487d9c63-289c-4e0f-bb31-a1ea12443bd1 -> de executive a gral
    # {"id": "487d9c63-289c-4e0f-bb31-a1ea12443bd1", "estado_en_momento": "gral"},  # era executive antes
    #
    # # 81cd053c-3d81-4e7d-8d2b-9ae3c9a0c9e4 -> de executive a gral
    # {"id": "81cd053c-3d81-4e7d-8d2b-9ae3c9a0c9e4", "estado_en_momento": "gral"},  # era executive antes
    # # 291844ab-ec15-4429-8e7c-68282770b868 -> de executive a tracking
    # {"id": "291844ab-ec15-4429-8e7c-68282770b868", "estado_en_momento": "tracking"},  # era executive antes
    # # 6200d398-938e-439f-a865-c2c85d17c6cd -> de executive a tracking
    # {"id": "6200d398-938e-439f-a865-c2c85d17c6cd", "estado_en_momento": "tracking"},  # era executive antes
    # # ac5de560-2f06-4d61-9e2c-e2626bfe814c -> de executive a tracking
    # {"id": "ac5de560-2f06-4d61-9e2c-e2626bfe814c", "estado_en_momento": "tracking"},  # era executive antes
    # # 2cf92009-340c-45a3-9677-59c3b0e33de1 -> de executive a gral
    # {"id": "2cf92009-340c-45a3-9677-59c3b0e33de1", "estado_en_momento": "gral"},  # era executive antes
    # # d06fa573-8d68-47e8-b901-a668489a44bb -> de executive a gral
    # {"id": "d06fa573-8d68-47e8-b901-a668489a44bb", "estado_en_momento": "gral"},  # era executive antes
    # # 4c2b5de8-2bda-4df3-afbd-c4de786931af -> de executive a gral
    # {"id": "4c2b5de8-2bda-4df3-afbd-c4de786931af", "estado_en_momento": "gral"},  # era executive antes
    # # c0206c56-8ac1-41d1-9294-4203ff73a0ea -> de executive a gral
    # {"id": "c0206c56-8ac1-41d1-9294-4203ff73a0ea", "estado_en_momento": "gral"},  # era executive antes
    # # 996d3d68-c201-48dc-bdf5-637d28521746 -> de executive a gral
    # {"id": "996d3d68-c201-48dc-bdf5-637d28521746", "estado_en_momento": "gral"},  # era executive antes
    # # 6518c77d-3952-4abf-b4d6-186812b79321 -> de executive a gral
    # {"id": "6518c77d-3952-4abf-b4d6-186812b79321", "estado_en_momento": "gral"},  # era executive antes
    # # 0639f7cd-d7f9-408b-8929-bac16113d564 -> de executive a tracking
    # {"id": "0639f7cd-d7f9-408b-8929-bac16113d564", "estado_en_momento": "tracking"},  # era executive antes
    # # 0e0d67d8-e724-4493-b40c-fab2e6e21e33 -> de executive a gral
    # {"id": "0e0d67d8-e724-4493-b40c-fab2e6e21e33", "estado_en_momento": "gral"},  # era executive antes
    # # c1be2007-562b-45fc-b5f1-6bfde6f533ab -> de executive a gral
    # {"id": "c1be2007-562b-45fc-b5f1-6bfde6f533ab", "estado_en_momento": "gral"},  # era executive antes
    # # 584b6bde-e7cd-43db-b9b0-bf293b7caf28 -> de executive a gral
    # {"id": "584b6bde-e7cd-43db-b9b0-bf293b7caf28", "estado_en_momento": "gral"},  # era executive antes
    # # 4dc884cb-9510-4023-b049-35f6dcc93ef2 -> de executive a gral
    # {"id": "4dc884cb-9510-4023-b049-35f6dcc93ef2", "estado_en_momento": "gral"},  # era executive antes
    # # 64c3ee63-1e61-47bf-91fd-abb96737a437 -> de executive a gral
    # {"id": "64c3ee63-1e61-47bf-91fd-abb96737a437", "estado_en_momento": "gral"},  # era executive antes
    # # 7834b0f9-7d1b-4fe2-ac20-085a943f482b -> de executive a gral
    # {"id": "7834b0f9-7d1b-4fe2-ac20-085a943f482b", "estado_en_momento": "gral"},  # era executive antes
    # # a075f0e3-1163-4817-b3c4-4de5dddc5668 -> de executive a gral
    # {"id": "a075f0e3-1163-4817-b3c4-4de5dddc5668", "estado_en_momento": "gral"},  # era executive antes
    # # 3f3a4a1b-2e60-4450-ab13-8d87494ae579 -> de tracking a gral
    # {"id": "3f3a4a1b-2e60-4450-ab13-8d87494ae579", "estado_en_momento": "gral"}, # era tracking antes

]


def apply_corrections(corrections):
    '''
    Function that applies the audited corrections to 'estado_en_momento' column in 'conversaciones' table, in order to
    properly train the models.
    :param corrections:
    :return:
    '''
    required_messages = pd.read_csv("required_messages.csv")

    # load whatever's already been logged in previous runs -- this is what makes the
    # log cumulative instead of getting wiped out every time this script runs
    log_path = Path("audit_corrections_log.json")
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            correction_log = json.load(f)
    else:
        correction_log = []

    for correction in corrections:
        #breakpoint()
        row_to_update = required_messages[required_messages['id'] == correction['id']]

        if row_to_update.empty:
            print(f"WARNING: flagged id {correction['id']} not found in required_messages.csv -> check for a typo")
            continue

        row_to_update = row_to_update.iloc[0]
        # we use .iloc[0] to get the first row of a dataframe (in case there are repeated ID's)

        id_assistant = row_to_update['id_assistant']

        # fetch the CURRENT (pre-update) value live from Supabase, right before overwriting it --
        # guarantees the logged "previous" value is accurate even if required_messages.csv is stale
        current_state_result = (
            supabase_client
            .table("conversaciones")
            .select("estado_en_momento")
            .eq("id", id_assistant)
            .execute()
        )

        if not current_state_result.data:
            print(f"WARNING: assistant id {id_assistant} (for flagged id {correction['id']}) not found in Supabase")
            continue

        previous_estado = current_state_result.data[0]["estado_en_momento"]

        result = (
            supabase_client
            .table("conversaciones")
            .update({"estado_en_momento": correction["estado_en_momento"]})
            .eq("id", id_assistant)
            .execute()
        )


        rows_updated = len(result.data)
        if rows_updated == 0:
            print(f"WARNING: next-row id {id_assistant} (for flagged id {correction['id']}) matched 0 rows")
            continue
        else:
            print(f"Updated NEXT row (id {id_assistant}, the assistant's reply following {correction['id']}) "
                  f"-> estado_en_momento = '{correction['estado_en_momento']}'")

        correction_log.append({
            "id": correction['id'],
            "message_current": row_to_update['message_current'],
            "id_assistant": id_assistant,
            "previous_estado_en_momento": previous_estado,
            "current_estado_en_momento": correction['estado_en_momento'],
            "created_at": row_to_update['created_at'],
            "applied_at": datetime.now().isoformat(),

        })

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(correction_log, f, indent=2, ensure_ascii=False)
    print(f"\nLog now has {len(correction_log)} total correction record(s) in {log_path}")


def main():
    apply_corrections(corrections)





if __name__ == "__main__":
    main()