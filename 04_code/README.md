# Code

## `ros2_noeuds/`
Version finale (15 octobre 2026) des deux nœuds écrits par Eya, extraits en lecture seule de l'image de la
Raspberry Pi (`pi_backup_11_2026.img`). Ils appartiennent au paquet ROS 2 `robot_middleware`, qui contient
aussi le code d'autres équipes (non copié ici).

- `strawberry_inference_node.py` : MQTT → AprilTags → homographie → interpolation bilinéaire → EfficientNet-B0
  → `/strawberry/result`.
- `strawberry_sorter_node.py` : `/strawberry/result` → séquence de tri via `/robot_cmd`, `/stm32_cmd`.

Les paquets de l'équipe (`roboterarm_config`, `roboterarm_description`, `my_robot_interfaces`,
`strawberry_localisation`) restent dans `D:\pi\pi_extracted\home\ros2_ws\src`.

## `notebooks/`
`augmentation_ablation_B0_v4.ipynb` : étude de robustesse complète (Colab, GPU T4). Nécessite
`strawberry_common.py`, présent sur le Drive du projet.

## `simulation/`
Sources ROS 2 de la machine virtuelle de simulation (`src/`), copiées depuis la VM. L'environnement Python `.venv` n'est pas copié ; la clé d'API Roboflow écrite en dur dans `strawberry_inference_node.py` a été retirée de cette copie (la définir dans la variable d'environnement `ROBOFLOW_API_KEY`).
Lancement :

```bash
ros2 launch roboterarm_config unity_simulation.launch.py use_sim:=true
python3 <ros2_ws>/src/robot_middleware/robot_middleware/strawberry_inference_node.py   # dans .venv
mosquitto_sub -h localhost -p 1883 -t strawberry/result -v
```
