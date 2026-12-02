#!/usr/bin/env bash
# Archive-based active-learning arm, as published. Verbatim record - do not edit.
# Tool directory: new_archive_training
# This is the resume invocation (from round 12, stage sampling); the original
# run used the same flags without --resume/--resume_round/--resume_from.
#
# The paths below are the author's own. The receptor, Glide grid and
# reference pose they point at are in ../6CM4_case_study/ - see
# README.md in this directory for the mapping.

python -u /home/wei/Desktop/DiffSBDD/DiffSBDD_model/new_archive_training/active_learning_loop.py \
  --resume \
  --resume_round 12 \
  --resume_from sampling \
  --run_dir /home/wei/Desktop/DiffSBDD/archive_training/archive_training_all_filters_stereo0_3_modern \
  --num_rounds 100 \
  --initial_checkpoint /home/wei/Desktop/DiffSBDD/DiffSBDD_model/checkpoints/crossdocked_fullatom_cond.ckpt \
  --initial_config /home/wei/Desktop/DiffSBDD/DiffSBDD_model/configs/crossdock_fullatom_cond.yml \
  --tools_dir /home/wei/Desktop/DiffSBDD/DiffSBDD_model/new_archive_training \
  --repo_dir /home/wei/Desktop/DiffSBDD/DiffSBDD_model \
  --pdbfile /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_grid_4_inter.pdb \
  --ref_ligand /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_ref_pose.sdf \
  --grid_zip /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_grid_ASP114_hbond.zip \
  --reference_pose /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_ref_pose.sdf \
  --receptor_pdb /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_grid_4_inter.pdb \
  --target_unique 20000 \
  --batch_n 50 \
  --sampling_batch_multiplier 2.0 \
  --allow_partial_sampling \
  --partial_min_unique 19000 \
  --parallel_sampling \
  --sampling_gpus 0,1 \
  --parallel_initial_oversample_factor 1.20 \
  --parallel_fill_oversample_factor 1.25 \
  --parallel_max_fill_rounds 5 \
  --parallel_fill_gpu 0 \
  --workers 40 \
  --num_cpu_threads 1 \
  --max_poses 5 \
  --dock_timeout 3600 \
  --docking_progress_write_every 25 \
  --glide_precision SP \
  --glide_postdock_npose 100 \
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
  --allow_zero_selection \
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
  --archive_training_mode cumulative_filter_pass \
  --archive_dedup_key_columns auto \
  --archive_keep_duplicate best_docking_score \
  --archive_max_size_ratio 0.5 \
  --min_archive_size_for_training 2 \
  --training_split_seed_per_round \
  --training_dataset_name crossdock_full \
  --training_dist_cutoff 8.0 \
  --training_split_policy random \
  --training_train_fraction 0.9 \
  --training_val_fraction 0.1 \
  --training_test_fraction 0.0 \
  --training_random_seed 42 \
  --finetune_lr 1.0e-5 \
  --finetune_n_epochs 60 \
  --finetune_batch_size 20 \
  --finetune_gpus 1 \
  --wandb_mode disabled \
  --finetune_size_distribution_policy preserve_prior \
  --disable_periodic_sampling_eval \
  2>&1 | tee /home/wei/Desktop/DiffSBDD/archive_training/logs/archive_all_filters_stereo0_3_modern_resume_round12_sampling.log
