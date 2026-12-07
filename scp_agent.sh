
lab_dir=Lab_114062108

set -eux

scp -r ./data/ agent:~/$lab_dir/
scp -r ./schemas/ agent:~/$lab_dir/

scp -r ./examples/*.py agent:~/$lab_dir/

scp -r ./*.py agent:~/$lab_dir/
scp -r ./src/*.py agent:~/$lab_dir/src/
scp -r ./src/data/*.py agent:~/$lab_dir/src/data/
scp -r ./src/chats/*.py agent:~/$lab_dir/src/chats/
scp -r ./src/core/*.py agent:~/$lab_dir/src/core/
scp -r ./src/core/managers/*.py agent:~/$lab_dir/src/core/managers/
scp -r ./src/extension/*.py agent:~/$lab_dir/src/extension/
scp -r ./src/tools/*.py agent:~/$lab_dir/src/tools/
scp -r ./src/utils/*.py agent:~/$lab_dir/src/utils/
scp -r ./src/validate/*.py agent:~/$lab_dir/src/validate/
