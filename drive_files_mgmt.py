# python3 -m drive_files_mgmt

import os
import io
import sys
from pathlib import Path
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload



# Google Drive credentials and tokens
DRIVE_CREDENTIALS =  os.getenv("DRIVE_CREDENTIALS", "client_secret_79215565592-f7eq6j3kv0mdl5vq41arb1l4mrdtdmu6.apps.googleusercontent.com.json")
# DRIVE_CREDENTIALS =  os.getenv("DRIVE_CREDENTIALS", "DRIVE_CREDENTIALS_270226.json")
DRIVE_TOKENS = os.getenv("DRIVE_TOKENS", "token.json")

# uplaoad the 4 base files from supabaseclient.py
BASE_FILES = [
    "required_messages.csv", # si
    "top_embeddings_and_models.json", # si
    "top_original_dimensions.json", # si
    "top_svd.pkl", # si
    "top_trained_models.pkl", # si
    "label_encoder.pkl", # si
    "target_distribution.png",
    "top_models_heatmap.png",
    "total_explained_variance_per_reduced_dimensions.png",
    "models_results_table.csv",
    "audit_corrections_log.json", # si
]

BASE_FILES_REQUIRED = [
    "required_messages.csv", # si
    "top_embeddings_and_models.json", # si
    "top_original_dimensions.json", # si
    "top_svd.pkl", # si
    "top_trained_models.pkl", # si
    "label_encoder.pkl", # si
    "models_results_table.csv", # si
    "audit_corrections_log.json", # si
]

DRIVE_FOLDER_ID = "1XYVtB4EFr99q2F4k74-k3zv9pZ3di20X" ## https://drive.google.com/drive/u/0/folders/1XYVtB4EFr99q2F4k74-k3zv9pZ3di20X
# look at the project URL, which will be smth like https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOp...
# everything after /folders/ is the folder ID
# search_folders_drive(folder_name="base_files")

RETRAIN_FOLDER_ID = "1oNFUyTy5-MTDXJlwTqOCDgOA5_F9UtMB" ## https://drive.google.com/drive/u/0/folders/1oNFUyTy5-MTDXJlwTqOCDgOA5_F9UtMB
KEEP_LAST_N = 5 # to keep at most, 5 historic files if a rollback is needed
# search_folders_drive(folder_name="retrain_files")



# this functions sets up the authenticated connection; every other function calls this function first
# loads token.json, checks if the saved access token is still valid; if is not valid, it silently refreshes and uses the
# refresh_token
# returns an authenticated connection object to Google Drive's API
def obtain_service(): # handles the refresh automatically

    creds = None
    SCOPES = [
        "https://www.googleapis.com/auth/drive"
    ]
    CREDENTIALS_PATH = os.path.join(
        os.path.dirname(__file__), DRIVE_CREDENTIALS
    )
    TOKENS_PATH = os.path.join(
        os.path.dirname(__file__), DRIVE_TOKENS
    )

    if os.path.exists(TOKENS_PATH):
        creds = Credentials.from_authorized_user_file(
            TOKENS_PATH, SCOPES
        )

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as e:
                print(f"Token expirado/revocado, regenerando: {e}")
                # delete the invalid token and force a new flow
                os.remove(TOKENS_PATH)
                creds = None

        if not creds:
            flow = InstalledAppFlow.from_client_secrets_file(
                CREDENTIALS_PATH, SCOPES
            )
            creds = flow.run_local_server(port=8080)

        with open(TOKENS_PATH, "w") as token:
            token.write(creds.to_json())

    try:
        return build("drive", "v3", credentials=creds)

    except HttpError as error:
        print(f"An error occurred: {error}")
        return None


# function that looks up folder details either by exact ID or by folder name
# upload_file_to_drive() function calls this internally when we give it a folder_name, instead of folder_id
def search_folders_drive(folder_name=None, folder_id=None):
    """
    Args:
        folder_name (str, optional): Name of the folder to search (can be a partial name)
        folder_id (str, optional): specific ID of the folder

    Returns:
        List[Dict]: list of found folders
    """
    service = obtain_service()

    if not service:
        print("❌ The Drive service is unavailable")
        return []

    try:
        # If we have a folder_id, search directly by ID
        if folder_id:
            print(f"🔍 Searching folder by ID: {folder_id}")

            folder = service.files().get(
                fileId=folder_id,
                fields="id, name, createdTime, modifiedTime, webViewLink, parents"
            ).execute()

            # Verify it's a folder
            if folder.get('mimeType') != 'application/vnd.google-apps.folder':
                print(f"⚠️ The provided ID is not a folder")
                return []

            print(f"\n✅ Folder found:")
            print(f"📁 Name: {folder['name']}")
            print(f"   ID: {folder['id']}")
            print(f"   Link: {folder.get('webViewLink', 'N/A')}")
            print(f"   Modified: {folder.get('modifiedTime', 'N/A')}")

            return [folder]

        # If we have to look up by folder name
        if folder_name:
            print(f"🔍 Looking folders by name: '{folder_name}'")

            # Query to search folders only by name
            query = f"mimeType='application/vnd.google-apps.folder' and name contains '{folder_name}' and trashed=false"

            results = service.files().list(
                q=query,
                pageSize=50,
                fields="files(id, name, createdTime, modifiedTime, webViewLink, parents)",
                orderBy="name"
            ).execute()

            folders = results.get('files', [])

            if not folders:
                print(f'⚠️ No folders with name "{folder_name}" were found')
                return []

            print(f'\n✅ Found {len(folders)} folder(s):\n')
            print("=" * 80)

            for folder in folders:
                print(f"📁 Nombre: {folder['name']}")
                print(f"   ID: {folder['id']}")
                print(f"   Link: {folder.get('webViewLink', 'N/A')}")
                print(f"   Modificado: {folder.get('modifiedTime', 'N/A')}")
                print("-" * 80)

            return folders

        print("❌ You must provide a folder_name or folder_id")
        return []

    except HttpError as error:
        print(f'❌ Error searching folder: {error}')
        return []



# function that takes a path to a file on my local computer and uploads it to a specific Drive folder
# destination folder is pointed by either folder_id (exact, preferred) or by folder_name
# in this project -> used to upload our one-time base-file (top models, embeddings, svd & original_components) & to
# upload retrain artifacts
def upload_file_to_drive(local_file_route, folder_name=None, folder_id=None):
    """
    Arguments:
        local_file_route (str): Route of the file in my computar (example: "./document.xlsx")
        folder_name (str, optional): Name of the destination folder on Drive
        folder_id (str, optional): ID of the destination folder on Drive (more precise)

    Returns:
        dict: Information on the uploaded file (id, name, webViewLink)
    """
    service = obtain_service()

    if not service:
        print("❌ The service could NOT be obtained from Drive")
        return None

    if not os.path.exists(local_file_route):
        print(f"❌ The file does NOT exists: {local_file_route}")
        return None

    try:
        name_file = os.path.basename(local_file_route)

        if folder_name and not folder_id:
            folders = search_folders_drive(folder_name=folder_name)
            if folders:
                folder_id = folders[0]['id']
                print(f"📁 Using folder: {folders[0]['name']} (ID: {folder_id})")
            else:
                print(f"⚠️ The folder '{folder_name}' was not found. Uploading to root.")

        mime_types = {
            '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            '.xls': 'application/vnd.ms-excel',
            '.pdf': 'application/pdf',
            '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            '.doc': 'application/msword',
            '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
            '.txt': 'text/plain',
            '.csv': 'text/csv',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png'
        }
        extension = os.path.splitext(name_file)[1].lower()
        mime_type = mime_types.get(extension, 'application/octet-stream')

        # check whether a file with this exact name already exists in this folder
        existing_file_id = None
        if folder_id:
            query = f"name='{name_file}' and '{folder_id}' in parents and trashed=false"
            results = service.files().list(q=query, fields="files(id, name)").execute()
            existing = results.get('files', [])
            if existing:
                existing_file_id = existing[0]['id']

        from googleapiclient.http import MediaFileUpload
        media = MediaFileUpload(local_file_route, mimetype=mime_type, resumable=True)

        if existing_file_id:
            print(f"🔁 Overwriting existing file: {name_file}")
            file = service.files().update(
                fileId=existing_file_id,
                media_body=media,
                fields='id, name, webViewLink, webContentLink, size'
            ).execute()
        else:
            print(f"📤 Uploading new file: {name_file}")
            file_metadata = {'name': name_file}
            if folder_id:
                file_metadata['parents'] = [folder_id]
            file = service.files().create(
                body=file_metadata,
                media_body=media,
                fields='id, name, webViewLink, webContentLink, size'
            ).execute()

        size_mb = int(file.get('size', 0)) / (1024 * 1024)
        print(f"\n✅ File uploaded successfully!")
        print(f"📄 Name: {file.get('name')}")
        print(f"🆔 ID: {file.get('id')}")
        print(f"📊 Size: {size_mb:.2f} MB")
        print(f"🔗 Link: {file.get('webViewLink')}")

        return {
            'success': True,
            'file_id': file.get('id'),
            'file_name': file.get('name'),
            'web_view_link': file.get('webViewLink'),
            'web_content_link': file.get('webContentLink'),
            'size': file.get('size')
        }

    except HttpError as error:
        print(f'❌ Error uploading file: {error}')
        return {'success': False, 'error': str(error)}
    except Exception as e:
        print(f'❌ Unexpected error: {e}')
        return {'success': False, 'error': str(e)}


def list_files_in_folder(folder_name=None, folder_id=None):
    service = obtain_service()

    if not service:
        raise RuntimeError("The Drive service could not be obtained -- check credentials/token")

    if not folder_id and folder_name:
        folders = search_folders_drive(folder_name=folder_name)
        if not folders:
            return []
        folder_id = folders[0]['id']
        print(f"\n📂 Using folder: {folders[0]['name']} (ID: {folder_id})")

    if not folder_id:
        raise ValueError("You must provide folder_name or folder_id")

    print(f"\n🔍 Listing files in the folder...")

    query = f"'{folder_id}' in parents and trashed=false"

    try:
        results = service.files().list(
            q=query,
            pageSize=100,
            fields="nextPageToken, files(id, name, mimeType, size, createdTime, modifiedTime, webViewLink, webContentLink)",
            orderBy="name"
        ).execute()
    except HttpError as error:
        # re-raise instead of swallowing -- an API failure must never look identical
        # to "this folder genuinely has no files"
        raise RuntimeError(f"Failed to list files in folder {folder_id}: {error}") from error

    files = results.get('files', [])

    if not files:
        print('⚠️ The folder has no files.')
        return []

    print(f'\n📄 Found files: {len(files)}\n')
    print("=" * 80)
    for file in files:
        print(f"📄 Name: {file['name']}")
        print(f"   ID: {file['id']}")
        print(f"   Type: {file['mimeType']}")
        if 'size' in file:
            size_mb = int(file['size']) / (1024 * 1024)
            print(f"   Size: {size_mb:.2f} MB")
        print(f"   Link: {file.get('webViewLink', 'N/A')}")
        print(f"   Modified: {file.get('modifiedTime', 'N/A')}")
        print("-" * 80)

    return files


def list_files_in_folder_previous(folder_name=None, folder_id=None):
    """
    Function that lists all the files inside a specific folder sync_retrain_folder_to_drive() function uses this to see
    what is already up before deciding what to rotate out download_latest_models() function uses this to find the _latest files
    Args:
        folder_name (str): Name of the file (search by name)
        folder_id (str): Folder ID (more precise)

    Returns:
        List[Dict]: List of the files in the folder
    """
    service = obtain_service()

    if not service:
        print("❌ The drive service could not be obtained")
        return []

    try:
        # Si no tenemos folder_id, buscar por nombre
        if not folder_id and folder_name:
            folders = search_folders_drive(folder_name=folder_name)
            if not folders:
                return []
            folder_id = folders[0]['id']
            print(f"\n📂 Using folder: {folders[0]['name']} (ID: {folder_id})")

        if not folder_id:
            print("❌ You must provide folder_name or folder_id")
            return []

        print(f"\n🔍 Listing files in the folder...")

        # Query to obtain files inside the folder
        query = f"'{folder_id}' in parents and trashed=false"

        results = service.files().list(
            q=query,
            pageSize=100,
            fields="nextPageToken, files(id, name, mimeType, size, createdTime, modifiedTime, webViewLink, webContentLink)",
            orderBy="name"
        ).execute()

        files = results.get('files', [])

        if not files:
            print('⚠️ The folder has no files.')
            return []

        print(f'\n📄 Found files: {len(files)}\n')
        print("=" * 80)

        for file in files:
            print(f"📄 Name: {file['name']}")
            print(f"   ID: {file['id']}")
            print(f"   Type: {file['mimeType']}")

            if 'size' in file:
                size_mb = int(file['size']) / (1024 * 1024)
                print(f"   Size: {size_mb:.2f} MB")

            print(f"   Link: {file.get('webViewLink', 'N/A')}")
            print(f"   Modified: {file.get('modifiedTime', 'N/A')}")
            print("-" * 80)

        return files

    except HttpError as error:
        print(f'❌ Error listing files: {error}')
        return []


# function that downloads a specific file from Google Drive and saves it on my local disk, given its Drive file ID (not its name)
# prints download progress percentage as it goes
def download_file(file_id, destination_route):
    """
    Args:
        file_id (str): file ID on Drive
        destination_route (str): Route to store the file

    Returns:
        bool: True if the file was downloaded successfully
    """
    service = obtain_service()

    if not service:
        print("❌ The Drive service could not be obtained")
        return False

    try:
        print(f"📥 Downloading file...")

        request = service.files().get_media(fileId=file_id)

        fh = io.FileIO(destination_route, 'wb')
        downloader = MediaIoBaseDownload(fh, request)

        done = False
        while done is False:
            status, done = downloader.next_chunk()
            print(f"📊 Download {int(status.progress() * 100)}%")

        print(f"✅ File downloaded on: {destination_route}")
        return True

    except HttpError as error:
        print(f'❌ Error downloading file: {error}')
        return False


# roll-back management function, it
# 1. uploads every file currently on my local files/ folder to Drive
# 2. cleans up Drive itself -> grouping files by type (stripping off timestamp), sorting each group newest-first, and
# deleting anyting beyond my KEEP_LAST_N (5)
# run this at the end of each retrain_top3_models.py
def sync_retrain_folder_to_drive(new_files, folder_id=RETRAIN_FOLDER_ID, keep_last_n=KEEP_LAST_N):

    failed_uploads = []

    # Part 1: upload every file in local /files folder to Drive
    for local_file in new_files:
        result = upload_file_to_drive(str(local_file), folder_id=folder_id)
        # pushes every file currently in my local /files/ folder (the retrain files)
        if result is None or result.get('success') is False:
            failed_uploads.append(str(local_file))

        if failed_uploads:
            raise RuntimeError(f"{len(failed_uploads)} file(s) failed to upload to Drive: {failed_uploads}")

    # Part 2: finds what's now in Drive
    files = list_files_in_folder(folder_id=folder_id)
    # returns a list of dictionaries, each describing one file (id, name, mimeType, etc.)

    # Part 3: group files by type, ignoring their timestamp
    grouped = {} # starts an empty dictionary that will end up looking like
    # {"top_trained_models": [file1, file2, ...], "top_svd_models": [...], ...} —> one list per distinct file type.

    for file in files:
        name = file["name"]
        if "_latest" in name:
            continue # skips the _latest files, these are excluded from rotation, since there sould be one of each
            # and it should never be deleted
        prefix = name.rsplit("_", 2)[0] # strips the timestamp off the filename to figure out what type of file this is
        grouped.setdefault(prefix, []).append(file)

    # Part 4: delets anything beyond the last keep_last_n per type
    service = obtain_service() # gets a fresh authenticated connection

    for prefix, versions in grouped.items(): # walks though each file-type group one at a time
        # versions is the list of files belonging to that one type (ie, all the top_trained_models_* snapshots)
        versions.sort(key=lambda a: a["name"], reverse=True)  # sorts that goup's files by name, newest first
        # reverse = True -> flips the default ascending order to descending, so index 0 ends up being the most recent file
        for old_file in versions[keep_last_n:]: # keep everything from position keep_last_n onward
            service.files().delete(fileId=old_file["id"]).execute() # deletes each of the older files from Drive, permanently,
            # using its Drive-assigned ID
            print(f"Deleted old Drive version: {old_file['name']}")


# makes our production server actually usable -> looks through a Drive folder for every file with _latest in its name and downloads each one locally, under its original filename
# functions that finds every file in the Drive folder whose name contains _latest, and downloads each one to the local
# filesystem under its original name
# run once, on the server, right before app.py's existing startup code tries to joblib.load(...) the same filenames ->
# so the server always starts up with whatever the most recently PROMOTED retrain cycle produced
def download_latest_models(folder_id):
    files = list_files_in_folder(folder_id=folder_id)
    for file in files:
        if "_latest" in file["name"]:
            download_file(file["id"], file["name"])


def upload_files_first_time():

    # 1. upload the base files (supabaseclients.py's artifacts)
    for filename in BASE_FILES:
        result = upload_file_to_drive(filename, folder_id=DRIVE_FOLDER_ID)
        print(result)

    # 2) upload everything currently in retrain_files/ (full initial sync, not a single cycle's new files)
    retrain_files_dir = Path("retrain_files")
    all_retrain_files = list(retrain_files_dir.iterdir())
    sync_retrain_folder_to_drive(all_retrain_files, folder_id=RETRAIN_FOLDER_ID)

def download_base_files(folder_name: str ="base_files"):
    
    contador = 0
    for BASE_FILE in BASE_FILES_REQUIRED:
        # if not os.path.exists(BASE_FILE):
        print(f"⚠️ Base file '{BASE_FILE}' does not exist locally. Downloading from Drive...")
        files = list_files_in_folder(folder_id=folder_id)
        file_to_download = next((file for file in files if file['name'] == BASE_FILE), None)
        if file_to_download:
            download_file(file_to_download['id'], BASE_FILE)
        else:
            raise RuntimeError(f"Base file '{BASE_FILE}' not found in Drive folder '{folder_name}'")
        # else:
        #     contador += 1
        #     print(f"✅ Base file '{BASE_FILE}' already exists locally. Skipping download.")
     
    if contador == len(BASE_FILES_REQUIRED):
        print("✅ All base files already exist locally. No downloads needed.")
        return
    
    service = obtain_service()

    if not service:
        raise RuntimeError("The Drive service could not be obtained -- check credentials/token")

    if folder_name:
        folders = search_folders_drive(folder_name=folder_name)
        folder_id = folders[0]['id']
        print(f"\n📂 Using folder: {folders[0]['name']} (ID: {folder_id})")

    if not folder_id:
        raise ValueError("You must provide folder_name or folder_id")

    print(f"\n🔍 Listing files in the folder...")
 
    query = f"'{folder_id}' in parents and trashed=false"

    try:
        results = service.files().list(
            q=query,
            pageSize=100,
            fields="nextPageToken, files(id, name, mimeType, size, createdTime, modifiedTime, webViewLink, webContentLink)",
            orderBy="name"
        ).execute()
    except HttpError as error:
        # re-raise instead of swallowing -- an API failure must never look identical
        # to "this folder genuinely has no files"
        raise RuntimeError(f"Failed to list files in folder {folder_id}: {error}") from error

    files = results.get('files', [])

    print(f'\n📄 Found files: {len(files)}\n')
    print("=" * 80)
    aux_files = {}
    for file in files:
        print(f"📄 Name: {file['name']}")
        print(f"   ID: {file['id']}")
        print(f"   Type: {file['mimeType']}")
        if 'size' in file:
            size_mb = int(file['size']) / (1024 * 1024)
            print(f"   Size: {size_mb:.2f} MB")
        print(f"   Link: {file.get('webViewLink', 'N/A')}")
        print(f"   Modified: {file.get('modifiedTime', 'N/A')}")
        print("-" * 80)

        if file['name'] in BASE_FILES_REQUIRED:
            aux_files[file['name']] = {
                "id": file['id'],
                "name": file['name']
            }
    
    for filename, file_info in aux_files.items():
        download_file(file_info['id'], filename)


if __name__ == "__main__":
    # upload_files_first_time()
    
    
    # list_files_in_folder(folder_name="base_files")
    # download_file(
    #     file_id="1tai4z1i-rQoP9I37e1G6m8IDzH2xqLqM",
    #     destination_route="top_svd.pkl"
    # )

    download_base_files()
        