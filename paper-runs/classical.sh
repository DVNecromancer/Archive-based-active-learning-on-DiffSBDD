#!/usr/bin/env bash
# Classical active-learning arm, as published. Verbatim record - do not edit.
# Tool directory: active_learning_tools_dynamic_gate
#
# Notes on flags that differ from the archive arm:
#   --gate_order ...all suffixed _1   every gate is in batch 1, so the whole
#                                     gate set is active from round 1 and no
#                                     further batch is ever unlocked. This is
#                                     equivalent to the archive arm's static
#                                     gates; the curriculum never advances.
#   --top_percent 100                 selects floor(n_eligible * 100/100) =
#                                     every eligible variant, i.e. a no-op.
#   --training_split_policy train_only  duplicates every example into train and
#                                     val (the archive arm used random 90:10).
#   --initial_config crossdock_ca_cond.yml  the architecture is taken from the
#                                     checkpoint's own hyperparameters, so this
#                                     differs only in name from the fullatom
#                                     config used by the archive arm - confirm
#                                     against round_001/08_finetune/
#                                     finetune_config_resolved.yml.
#
# The paths below are the author's own. The receptor, Glide grid and
# reference pose they point at are in ../6CM4_case_study/ - see
# README.md in this directory for the mapping.

python -u /home/wei/Desktop/DiffSBDD/DiffSBDD_model/active_learning_tools_dynamic_gate/active_learning_loop.py \
  --run_dir /home/wei/Desktop/DiffSBDD/archive_training/classical_all_stage1_controlled_stereo_target10000 \
  --num_rounds 100 \
  --overwrite_round_outputs \
  --initial_checkpoint /home/wei/Desktop/DiffSBDD/DiffSBDD_model/checkpoints/crossdocked_fullatom_cond.ckpt \
  --initial_config /home/wei/Desktop/DiffSBDD/DiffSBDD_model/configs/crossdock_ca_cond.yml \
  --tools_dir /home/wei/Desktop/DiffSBDD/DiffSBDD_model/active_learning_tools_dynamic_gate \
  --repo_dir /home/wei/Desktop/DiffSBDD/DiffSBDD_model \
  --pdbfile /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_grid_4_inter.pdb \
  --ref_ligand /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_ref_pose.sdf \
  --grid_zip /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_grid_ASP114_hbond.zip \
  --reference_pose /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_ref_pose.sdf \
  --receptor_pdb /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_grid_4_inter.pdb \
  --target_unique 20000 \
  --batch_n 50 \
  --sampling_gpu_ids 0 1 \
  --parallel_sampling_oversample_factor 1.10 \
  --parallel_sampling_max_waves 4 \
  --sampling_batch_multiplier 2.0 \
  --allow_partial_sampling \
  --partial_min_unique 19000 \
  --workers 30 \
  --num_cpu_threads 1 \
  --max_poses 5 \
  --dock_timeout 3600 \
  --docking_progress_write_every 25 \
  --glide_precision SP \
  --glide_postdock_npose 100 \
  --top_percent 100 \
  --no_shape_similarity \
  --required_mode explicit \
  --check_required_saltbridge \
  --required_resnum 114 \
  --required_resname ASP \
  --required_chain A \
  --required_target_atom_names OD1 OD2 \
  --required_pass_mode same_group \
  --required_contact_dist_max 4.0 \
  --required_hbond_h_acceptor_dist_max 2.5 \
  --required_hbond_donor_acceptor_dist_max 3.5 \
  --required_hbond_angle_min 120 \
  --required_compat_interaction_similarity none \
  --controlled_interaction "TRP:A:386|PiPi_ETF" \
  --controlled_interaction_mode all \
  --pose_metrics DS:1 \
  --variant_metrics DS:1 \
  --failed_variant_pose_policy docking_score \
  --gate_order "hbd_1,boiled_egg_yolk_1,chembl_ring_system_1,formal_charge_1,cation_count_1,rotatable_bonds_1,consecutive_rotatable_bonds_1,heavy_atom_count_1,stereocenter_count_1,structural_alerts_1,controlled_interaction_1,docking_score_1" \
  --gate_order_target_mode count \
  --gate_order_target_value 10000 \
  --hbd_min 0 \
  --hbd_max 2 \
  --require_boiled_egg_yolk \
  --require_chembl_ring_system \
  --formal_charge_min 0 \
  --formal_charge_max 1 \
  --cation_count_min 0 \
  --cation_count_max 1 \
  --rotatable_bonds_min 0 \
  --rotatable_bonds_max 6 \
  --consecutive_rotatable_bonds_min 0 \
  --consecutive_rotatable_bonds_max 5 \
  --heavy_atom_count_min 24 \
  --heavy_atom_count_max 34 \
  --stereocenter_count_min 0 \
  --stereocenter_count_max 3 \
  --require_no_structural_alerts \
  --docking_score_min -8.687 \
  --training_dataset_name crossdock_full \
  --training_dist_cutoff 8.0 \
  --training_split_policy train_only \
  --training_train_fraction 1.0 \
  --training_val_fraction 0.0 \
  --training_test_fraction 0.0 \
  --training_random_seed 42 \
  --finetune_lr 1.0e-5 \
  --finetune_n_epochs 60 \
  --finetune_batch_size 20 \
  --finetune_gpus 1 \
  --wandb_mode disabled \
  --finetune_size_distribution_policy preserve_prior \
  --disable_periodic_sampling_eval \
  2>&1 | tee /home/wei/Desktop/DiffSBDD/archive_training/logs/classical_all_stage1_controlled_stereo_target10000.log
