"""مولّد تلقائياً — مكتبة sb3_contrib لـ APL.

مكتبة sb3_contrib للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية sb3_contrib، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

SB3_CONTRIB_FUNCS = {
    "سب_3_كونتريب_ارس_ارس_ARS": "sb3_contrib.ars.ars.ARS",
    "سب_3_كونتريب_ارس_ارس_ARS_ضبط_باراميتيرس": "sb3_contrib.ars.ars.ARS.set_parameters",
    "سب_3_كونتريب_ارس_ارس_ARS_فرّغ_لوجس": "sb3_contrib.ars.ars.ARS.dump_logs",
    "سب_3_كونتريب_ارس_ارس_ARS_ليرن": "sb3_contrib.ars.ars.ARS.learn",
    "سب_3_كونتريب_ارس_ارس_ARS_يفالوات_كانديداتيس": "sb3_contrib.ars.ars.ARS.evaluate_candidates",
    "سب_3_كونتريب_ارس_بوليسيس_ARS_بوليسي": "sb3_contrib.ars.policies.ARSPolicy",
    "سب_3_كونتريب_ارس_بوليسيس_ARS_بوليسي_فوروارد": "sb3_contrib.ars.policies.ARSPolicy.forward",
    "سب_3_كونتريب_ارس_بوليسيس_ARS_لينير_بوليسي": "sb3_contrib.ars.policies.ARSLinearPolicy",
    "سب_3_كونتريب_بو_ريكورينت_بو_ريكورينت_ريكورينت_PPO": "sb3_contrib.ppo_recurrent.ppo_recurrent.RecurrentPPO",
    "سب_3_كونتريب_بو_ريكورينت_بو_ريكورينت_ريكورينت_PPO_ترين": "sb3_contrib.ppo_recurrent.ppo_recurrent.RecurrentPPO.train",
    "سب_3_كونتريب_بو_ريكورينت_بو_ريكورينت_ريكورينت_PPO_كوليكت_رولاوتس": "sb3_contrib.ppo_recurrent.ppo_recurrent.RecurrentPPO.collect_rollouts",
    "سب_3_كونتريب_بو_ريكورينت_بو_ريكورينت_ريكورينت_PPO_ليرن": "sb3_contrib.ppo_recurrent.ppo_recurrent.RecurrentPPO.learn",
    "سب_3_كونتريب_بو_ماسك_بو_ماسك_ماسكابل_PPO": "sb3_contrib.ppo_mask.ppo_mask.MaskablePPO",
    "سب_3_كونتريب_بو_ماسك_بو_ماسك_ماسكابل_PPO_بريديكت": "sb3_contrib.ppo_mask.ppo_mask.MaskablePPO.predict",
    "سب_3_كونتريب_بو_ماسك_بو_ماسك_ماسكابل_PPO_ترين": "sb3_contrib.ppo_mask.ppo_mask.MaskablePPO.train",
    "سب_3_كونتريب_بو_ماسك_بو_ماسك_ماسكابل_PPO_كوليكت_رولاوتس": "sb3_contrib.ppo_mask.ppo_mask.MaskablePPO.collect_rollouts",
    "سب_3_كونتريب_بو_ماسك_بو_ماسك_ماسكابل_PPO_ليرن": "sb3_contrib.ppo_mask.ppo_mask.MaskablePPO.learn",
    "سب_3_كونتريب_تربو_تربو_TRPO": "sb3_contrib.trpo.trpo.TRPO",
    "سب_3_كونتريب_تربو_تربو_TRPO_ترين": "sb3_contrib.trpo.trpo.TRPO.train",
    "سب_3_كونتريب_تربو_تربو_TRPO_ليرن": "sb3_contrib.trpo.trpo.TRPO.learn",
    "سب_3_كونتريب_تربو_تربو_TRPO_هيسيان_فيكتور_ضرب": "sb3_contrib.trpo.trpo.TRPO.hessian_vector_product",
    "سب_3_كونتريب_تقك_بوليسيس_TQC_بوليسي": "sb3_contrib.tqc.policies.TQCPolicy",
    "سب_3_كونتريب_تقك_بوليسيس_TQC_بوليسي_ريسيت_نويس": "sb3_contrib.tqc.policies.TQCPolicy.reset_noise",
    "سب_3_كونتريب_تقك_بوليسيس_TQC_بوليسي_ضبط_ترينينج_نمط": "sb3_contrib.tqc.policies.TQCPolicy.set_training_mode",
    "سب_3_كونتريب_تقك_بوليسيس_TQC_بوليسي_فوروارد": "sb3_contrib.tqc.policies.TQCPolicy.forward",
    "سب_3_كونتريب_تقك_بوليسيس_TQC_بوليسي_ماك_اكتور": "sb3_contrib.tqc.policies.TQCPolicy.make_actor",
    "سب_3_كونتريب_تقك_بوليسيس_TQC_بوليسي_ماك_كريتيك": "sb3_contrib.tqc.policies.TQCPolicy.make_critic",
    "سب_3_كونتريب_تقك_بوليسيس_اكتور": "sb3_contrib.tqc.policies.Actor",
    "سب_3_كونتريب_تقك_بوليسيس_اكتور_اكتيون_سجل_بروب": "sb3_contrib.tqc.policies.Actor.action_log_prob",
    "سب_3_كونتريب_تقك_بوليسيس_اكتور_جلب_اكتيون_ديست_بارامس": "sb3_contrib.tqc.policies.Actor.get_action_dist_params",
    "سب_3_كونتريب_تقك_بوليسيس_اكتور_جلب_ستد": "sb3_contrib.tqc.policies.Actor.get_std",
    "سب_3_كونتريب_تقك_بوليسيس_اكتور_ريسيت_نويس": "sb3_contrib.tqc.policies.Actor.reset_noise",
    "سب_3_كونتريب_تقك_بوليسيس_اكتور_فوروارد": "sb3_contrib.tqc.policies.Actor.forward",
    "سب_3_كونتريب_تقك_بوليسيس_كريتيك": "sb3_contrib.tqc.policies.Critic",
    "سب_3_كونتريب_تقك_بوليسيس_كريتيك_فوروارد": "sb3_contrib.tqc.policies.Critic.forward",
    "سب_3_كونتريب_تقك_بوليسيس_كن_بوليسي": "sb3_contrib.tqc.policies.CnnPolicy",
    "سب_3_كونتريب_تقك_بوليسيس_مولتي_ينبوت_بوليسي": "sb3_contrib.tqc.policies.MultiInputPolicy",
    "سب_3_كونتريب_تقك_تقك_TQC": "sb3_contrib.tqc.tqc.TQC",
    "سب_3_كونتريب_تقك_تقك_TQC_ترين": "sb3_contrib.tqc.tqc.TQC.train",
    "سب_3_كونتريب_تقك_تقك_TQC_ليرن": "sb3_contrib.tqc.tqc.TQC.learn",
    "سب_3_كونتريب_قردقن_بوليسيس_QRDQN_بوليسي": "sb3_contrib.qrdqn.policies.QRDQNPolicy",
    "سب_3_كونتريب_قردقن_بوليسيس_QRDQN_بوليسي_ضبط_ترينينج_نمط": "sb3_contrib.qrdqn.policies.QRDQNPolicy.set_training_mode",
    "سب_3_كونتريب_قردقن_بوليسيس_QRDQN_بوليسي_فوروارد": "sb3_contrib.qrdqn.policies.QRDQNPolicy.forward",
    "سب_3_كونتريب_قردقن_بوليسيس_QRDQN_بوليسي_ماك_كوانتيل_نيت": "sb3_contrib.qrdqn.policies.QRDQNPolicy.make_quantile_net",
    "سب_3_كونتريب_قردقن_بوليسيس_كن_بوليسي": "sb3_contrib.qrdqn.policies.CnnPolicy",
    "سب_3_كونتريب_قردقن_بوليسيس_كوانتيل_نيتورك": "sb3_contrib.qrdqn.policies.QuantileNetwork",
    "سب_3_كونتريب_قردقن_بوليسيس_كوانتيل_نيتورك_فوروارد": "sb3_contrib.qrdqn.policies.QuantileNetwork.forward",
    "سب_3_كونتريب_قردقن_بوليسيس_مولتي_ينبوت_بوليسي": "sb3_contrib.qrdqn.policies.MultiInputPolicy",
    "سب_3_كونتريب_قردقن_قردقن_QRDQN": "sb3_contrib.qrdqn.qrdqn.QRDQN",
    "سب_3_كونتريب_قردقن_قردقن_QRDQN_بريديكت": "sb3_contrib.qrdqn.qrdqn.QRDQN.predict",
    "سب_3_كونتريب_قردقن_قردقن_QRDQN_ترين": "sb3_contrib.qrdqn.qrdqn.QRDQN.train",
    "سب_3_كونتريب_قردقن_قردقن_QRDQN_ليرن": "sb3_contrib.qrdqn.qrdqn.QRDQN.learn",
    "سب_3_كونتريب_كروسق_بوليسيس_اكتور": "sb3_contrib.crossq.policies.Actor",
    "سب_3_كونتريب_كروسق_بوليسيس_اكتور_اكتيون_سجل_بروب": "sb3_contrib.crossq.policies.Actor.action_log_prob",
    "سب_3_كونتريب_كروسق_بوليسيس_اكتور_جلب_اكتيون_ديست_بارامس": "sb3_contrib.crossq.policies.Actor.get_action_dist_params",
    "سب_3_كونتريب_كروسق_بوليسيس_اكتور_جلب_ستد": "sb3_contrib.crossq.policies.Actor.get_std",
    "سب_3_كونتريب_كروسق_بوليسيس_اكتور_ريسيت_نويس": "sb3_contrib.crossq.policies.Actor.reset_noise",
    "سب_3_كونتريب_كروسق_بوليسيس_اكتور_ضبط_بن_ترينينج_نمط": "sb3_contrib.crossq.policies.Actor.set_bn_training_mode",
    "سب_3_كونتريب_كروسق_بوليسيس_اكتور_فوروارد": "sb3_contrib.crossq.policies.Actor.forward",
    "سب_3_كونتريب_كروسق_بوليسيس_كروس_Q_بوليسي": "sb3_contrib.crossq.policies.CrossQPolicy",
    "سب_3_كونتريب_كروسق_بوليسيس_كروس_Q_بوليسي_ريسيت_نويس": "sb3_contrib.crossq.policies.CrossQPolicy.reset_noise",
    "سب_3_كونتريب_كروسق_بوليسيس_كروس_Q_بوليسي_ضبط_ترينينج_نمط": "sb3_contrib.crossq.policies.CrossQPolicy.set_training_mode",
    "سب_3_كونتريب_كروسق_بوليسيس_كروس_Q_بوليسي_فوروارد": "sb3_contrib.crossq.policies.CrossQPolicy.forward",
    "سب_3_كونتريب_كروسق_بوليسيس_كروس_Q_بوليسي_ماك_اكتور": "sb3_contrib.crossq.policies.CrossQPolicy.make_actor",
    "سب_3_كونتريب_كروسق_بوليسيس_كروس_Q_بوليسي_ماك_كريتيك": "sb3_contrib.crossq.policies.CrossQPolicy.make_critic",
    "سب_3_كونتريب_كروسق_بوليسيس_كروس_Q_كريتيك": "sb3_contrib.crossq.policies.CrossQCritic",
    "سب_3_كونتريب_كروسق_بوليسيس_كروس_Q_كريتيك_ضبط_بن_ترينينج_نمط": "sb3_contrib.crossq.policies.CrossQCritic.set_bn_training_mode",
    "سب_3_كونتريب_كروسق_بوليسيس_كروس_Q_كريتيك_فوروارد": "sb3_contrib.crossq.policies.CrossQCritic.forward",
    "سب_3_كونتريب_كروسق_كروسق_كروس_Q": "sb3_contrib.crossq.crossq.CrossQ",
    "سب_3_كونتريب_كروسق_كروسق_كروس_Q_ترين": "sb3_contrib.crossq.crossq.CrossQ.train",
    "سب_3_كونتريب_كروسق_كروسق_كروس_Q_ليرن": "sb3_contrib.crossq.crossq.CrossQ.learn",
    "سب_3_كونتريب_كومون_تورتش_ليرس_باتش_رينورم": "sb3_contrib.common.torch_layers.BatchRenorm",
    "سب_3_كونتريب_كومون_تورتش_ليرس_باتش_رينورم_1_د": "sb3_contrib.common.torch_layers.BatchRenorm1d",
    "سب_3_كونتريب_كومون_تورتش_ليرس_باتش_رينورم_فوروارد": "sb3_contrib.common.torch_layers.BatchRenorm.forward",
    "سب_3_كونتريب_كومون_تورتش_ليرس_باتش_رينورم_يكسترا_ريبر": "sb3_contrib.common.torch_layers.BatchRenorm.extra_repr",
    "سب_3_كونتريب_كومون_ريكورينت_بوفيرس_إنشاء_سيكوينسيرس": "sb3_contrib.common.recurrent.buffers.create_sequencers",
    "سب_3_كونتريب_كومون_ريكورينت_بوفيرس_حشو": "sb3_contrib.common.recurrent.buffers.pad",
    "سب_3_كونتريب_كومون_ريكورينت_بوفيرس_حشو_اند_سطّح": "sb3_contrib.common.recurrent.buffers.pad_and_flatten",
    "سب_3_كونتريب_كومون_ريكورينت_بوفيرس_ريكورينت_رولاوت_بوفير": "sb3_contrib.common.recurrent.buffers.RecurrentRolloutBuffer",
    "سب_3_كونتريب_كومون_ريكورينت_بوفيرس_ريكورينت_رولاوت_بوفير_أضف": "sb3_contrib.common.recurrent.buffers.RecurrentRolloutBuffer.add",
    "سب_3_كونتريب_كومون_ريكورينت_بوفيرس_ريكورينت_رولاوت_بوفير_جلب": "sb3_contrib.common.recurrent.buffers.RecurrentRolloutBuffer.get",
    "سب_3_كونتريب_كومون_ريكورينت_بوفيرس_ريكورينت_رولاوت_بوفير_ريسيت": "sb3_contrib.common.recurrent.buffers.RecurrentRolloutBuffer.reset",
    "سب_3_كونتريب_كومون_ريكورينت_بوفيرس_ريكورينت_قاموس_رولاوت_بوفير": "sb3_contrib.common.recurrent.buffers.RecurrentDictRolloutBuffer",
    "سب_3_كونتريب_كومون_ريكورينت_بوفيرس_ريكورينت_قاموس_رولاوت_بوفير_أضف": "sb3_contrib.common.recurrent.buffers.RecurrentDictRolloutBuffer.add",
    "سب_3_كونتريب_كومون_ريكورينت_بوفيرس_ريكورينت_قاموس_رولاوت_بوفير_جلب": "sb3_contrib.common.recurrent.buffers.RecurrentDictRolloutBuffer.get",
    "سب_3_كونتريب_كومون_ريكورينت_بوفيرس_ريكورينت_قاموس_رولاوت_بوفير_ريسيت": "sb3_contrib.common.recurrent.buffers.RecurrentDictRolloutBuffer.reset",
    "سب_3_كونتريب_كومون_ريكورينت_بوليسيس_ريكورينت_اكتور_كريتيك_بوليسي": "sb3_contrib.common.recurrent.policies.RecurrentActorCriticPolicy",
    "سب_3_كونتريب_كومون_ريكورينت_بوليسيس_ريكورينت_اكتور_كريتيك_بوليسي_بريديكت": "sb3_contrib.common.recurrent.policies.RecurrentActorCriticPolicy.predict",
    "سب_3_كونتريب_كومون_ريكورينت_بوليسيس_ريكورينت_اكتور_كريتيك_بوليسي_بريديكت_قيم": "sb3_contrib.common.recurrent.policies.RecurrentActorCriticPolicy.predict_values",
    "سب_3_كونتريب_كومون_ريكورينت_بوليسيس_ريكورينت_اكتور_كريتيك_بوليسي_جلب_ديستريبوتيون": "sb3_contrib.common.recurrent.policies.RecurrentActorCriticPolicy.get_distribution",
    "سب_3_كونتريب_كومون_ريكورينت_بوليسيس_ريكورينت_اكتور_كريتيك_بوليسي_فوروارد": "sb3_contrib.common.recurrent.policies.RecurrentActorCriticPolicy.forward",
    "سب_3_كونتريب_كومون_ريكورينت_بوليسيس_ريكورينت_اكتور_كريتيك_بوليسي_يفالوات_اكتيونس": "sb3_contrib.common.recurrent.policies.RecurrentActorCriticPolicy.evaluate_actions",
    "سب_3_كونتريب_كومون_ريكورينت_بوليسيس_ريكورينت_اكتور_كريتيك_كن_بوليسي": "sb3_contrib.common.recurrent.policies.RecurrentActorCriticCnnPolicy",
    "سب_3_كونتريب_كومون_ريكورينت_بوليسيس_ريكورينت_مولتي_ينبوت_اكتور_كريتيك_بوليسي": "sb3_contrib.common.recurrent.policies.RecurrentMultiInputActorCriticPolicy",
    "سب_3_كونتريب_كومون_ريكورينت_نوع_الياسيس_RNN_ستاتيس": "sb3_contrib.common.recurrent.type_aliases.RNNStates",
    "سب_3_كونتريب_كومون_ريكورينت_نوع_الياسيس_ريكورينت_رولاوت_بوفير_سامبليس": "sb3_contrib.common.recurrent.type_aliases.RecurrentRolloutBufferSamples",
    "سب_3_كونتريب_كومون_ريكورينت_نوع_الياسيس_ريكورينت_قاموس_رولاوت_بوفير_سامبليس": "sb3_contrib.common.recurrent.type_aliases.RecurrentDictRolloutBufferSamples",
    "سب_3_كونتريب_كومون_فيك_ينف_اسينك_يفال_اسينك_يفال": "sb3_contrib.common.vec_env.async_eval.AsyncEval",
    "سب_3_كونتريب_كومون_فيك_ينف_اسينك_يفال_اسينك_يفال_أغلق": "sb3_contrib.common.vec_env.async_eval.AsyncEval.close",
    "سب_3_كونتريب_كومون_فيك_ينف_اسينك_يفال_اسينك_يفال_تزامن_وبس_رمس": "sb3_contrib.common.vec_env.async_eval.AsyncEval.sync_obs_rms",
    "سب_3_كونتريب_كومون_فيك_ينف_اسينك_يفال_اسينك_يفال_جلب_ريسولتس": "sb3_contrib.common.vec_env.async_eval.AsyncEval.get_results",
    "سب_3_كونتريب_كومون_فيك_ينف_اسينك_يفال_اسينك_يفال_جلب_وبس_رمس": "sb3_contrib.common.vec_env.async_eval.AsyncEval.get_obs_rms",
    "سب_3_كونتريب_كومون_فيك_ينف_اسينك_يفال_اسينك_يفال_سيد": "sb3_contrib.common.vec_env.async_eval.AsyncEval.seed",
    "سب_3_كونتريب_كومون_فيك_ينف_اسينك_يفال_اسينك_يفال_سيند_جوبس": "sb3_contrib.common.vec_env.async_eval.AsyncEval.send_jobs",
    "سب_3_كونتريب_كومون_فيك_ينف_اسينك_يفال_اسينك_يفال_ضبط_خيارات": "sb3_contrib.common.vec_env.async_eval.AsyncEval.set_options",
    "سب_3_كونتريب_كومون_ماسكابل_بوفيرس_ماسكابل_رولاوت_بوفير": "sb3_contrib.common.maskable.buffers.MaskableRolloutBuffer",
    "سب_3_كونتريب_كومون_ماسكابل_بوفيرس_ماسكابل_رولاوت_بوفير_أضف": "sb3_contrib.common.maskable.buffers.MaskableRolloutBuffer.add",
    "سب_3_كونتريب_كومون_ماسكابل_بوفيرس_ماسكابل_رولاوت_بوفير_جلب": "sb3_contrib.common.maskable.buffers.MaskableRolloutBuffer.get",
    "سب_3_كونتريب_كومون_ماسكابل_بوفيرس_ماسكابل_رولاوت_بوفير_ريسيت": "sb3_contrib.common.maskable.buffers.MaskableRolloutBuffer.reset",
    "سب_3_كونتريب_كومون_ماسكابل_بوفيرس_ماسكابل_رولاوت_بوفير_سامبليس": "sb3_contrib.common.maskable.buffers.MaskableRolloutBufferSamples",
    "سب_3_كونتريب_كومون_ماسكابل_بوفيرس_ماسكابل_قاموس_رولاوت_بوفير": "sb3_contrib.common.maskable.buffers.MaskableDictRolloutBuffer",
    "سب_3_كونتريب_كومون_ماسكابل_بوفيرس_ماسكابل_قاموس_رولاوت_بوفير_أضف": "sb3_contrib.common.maskable.buffers.MaskableDictRolloutBuffer.add",
    "سب_3_كونتريب_كومون_ماسكابل_بوفيرس_ماسكابل_قاموس_رولاوت_بوفير_جلب": "sb3_contrib.common.maskable.buffers.MaskableDictRolloutBuffer.get",
    "سب_3_كونتريب_كومون_ماسكابل_بوفيرس_ماسكابل_قاموس_رولاوت_بوفير_ريسيت": "sb3_contrib.common.maskable.buffers.MaskableDictRolloutBuffer.reset",
    "سب_3_كونتريب_كومون_ماسكابل_بوفيرس_ماسكابل_قاموس_رولاوت_بوفير_سامبليس": "sb3_contrib.common.maskable.buffers.MaskableDictRolloutBufferSamples",
    "سب_3_كونتريب_كومون_ماسكابل_بوليسيس_ماسكابل_اكتور_كريتيك_بوليسي": "sb3_contrib.common.maskable.policies.MaskableActorCriticPolicy",
    "سب_3_كونتريب_كومون_ماسكابل_بوليسيس_ماسكابل_اكتور_كريتيك_بوليسي_بريديكت": "sb3_contrib.common.maskable.policies.MaskableActorCriticPolicy.predict",
    "سب_3_كونتريب_كومون_ماسكابل_بوليسيس_ماسكابل_اكتور_كريتيك_بوليسي_بريديكت_قيم": "sb3_contrib.common.maskable.policies.MaskableActorCriticPolicy.predict_values",
    "سب_3_كونتريب_كومون_ماسكابل_بوليسيس_ماسكابل_اكتور_كريتيك_بوليسي_جلب_ديستريبوتيون": "sb3_contrib.common.maskable.policies.MaskableActorCriticPolicy.get_distribution",
    "سب_3_كونتريب_كومون_ماسكابل_بوليسيس_ماسكابل_اكتور_كريتيك_بوليسي_فوروارد": "sb3_contrib.common.maskable.policies.MaskableActorCriticPolicy.forward",
    "سب_3_كونتريب_كومون_ماسكابل_بوليسيس_ماسكابل_اكتور_كريتيك_بوليسي_يفالوات_اكتيونس": "sb3_contrib.common.maskable.policies.MaskableActorCriticPolicy.evaluate_actions",
    "سب_3_كونتريب_كومون_ماسكابل_بوليسيس_ماسكابل_اكتور_كريتيك_بوليسي_يكستراكت_فيتوريس": "sb3_contrib.common.maskable.policies.MaskableActorCriticPolicy.extract_features",
    "سب_3_كونتريب_كومون_ماسكابل_بوليسيس_ماسكابل_اكتور_كريتيك_كن_بوليسي": "sb3_contrib.common.maskable.policies.MaskableActorCriticCnnPolicy",
    "سب_3_كونتريب_كومون_ماسكابل_بوليسيس_ماسكابل_مولتي_ينبوت_اكتور_كريتيك_بوليسي": "sb3_contrib.common.maskable.policies.MaskableMultiInputActorCriticPolicy",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_بيرناولي_ديستريبوتيون": "sb3_contrib.common.maskable.distributions.MaskableBernoulliDistribution",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_ديستريبوتيون": "sb3_contrib.common.maskable.distributions.MaskableDistribution",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_ديستريبوتيون_ابلي_ماسكينج": "sb3_contrib.common.maskable.distributions.MaskableDistribution.apply_masking",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_ديستريبوتيون_بروبا_ديستريبوتيون_نيت": "sb3_contrib.common.maskable.distributions.MaskableDistribution.proba_distribution_net",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال": "sb3_contrib.common.maskable.distributions.MaskableCategorical",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ابلي_ماسكينج": "sb3_contrib.common.maskable.distributions.MaskableCategorical.apply_masking",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ديستريبوتيون": "sb3_contrib.common.maskable.distributions.MaskableCategoricalDistribution",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ديستريبوتيون_ابلي_ماسكينج": "sb3_contrib.common.maskable.distributions.MaskableCategoricalDistribution.apply_masking",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ديستريبوتيون_اكتيونس_فروم_بارامس": "sb3_contrib.common.maskable.distributions.MaskableCategoricalDistribution.actions_from_params",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ديستريبوتيون_بروبا_ديستريبوتيون": "sb3_contrib.common.maskable.distributions.MaskableCategoricalDistribution.proba_distribution",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ديستريبوتيون_بروبا_ديستريبوتيون_نيت": "sb3_contrib.common.maskable.distributions.MaskableCategoricalDistribution.proba_distribution_net",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ديستريبوتيون_سجل_بروب": "sb3_contrib.common.maskable.distributions.MaskableCategoricalDistribution.log_prob",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ديستريبوتيون_سجل_بروب_فروم_بارامس": "sb3_contrib.common.maskable.distributions.MaskableCategoricalDistribution.log_prob_from_params",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ديستريبوتيون_عينة": "sb3_contrib.common.maskable.distributions.MaskableCategoricalDistribution.sample",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ديستريبوتيون_نمط": "sb3_contrib.common.maskable.distributions.MaskableCategoricalDistribution.mode",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ديستريبوتيون_ينتروبي": "sb3_contrib.common.maskable.distributions.MaskableCategoricalDistribution.entropy",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_كاتيجوريكال_ينتروبي": "sb3_contrib.common.maskable.distributions.MaskableCategorical.entropy",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_مولتي_كاتيجوريكال_ديستريبوتيون": "sb3_contrib.common.maskable.distributions.MaskableMultiCategoricalDistribution",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_مولتي_كاتيجوريكال_ديستريبوتيون_ابلي_ماسكينج": "sb3_contrib.common.maskable.distributions.MaskableMultiCategoricalDistribution.apply_masking",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_مولتي_كاتيجوريكال_ديستريبوتيون_اكتيونس_فروم_بارامس": "sb3_contrib.common.maskable.distributions.MaskableMultiCategoricalDistribution.actions_from_params",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_مولتي_كاتيجوريكال_ديستريبوتيون_بروبا_ديستريبوتيون": "sb3_contrib.common.maskable.distributions.MaskableMultiCategoricalDistribution.proba_distribution",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_مولتي_كاتيجوريكال_ديستريبوتيون_بروبا_ديستريبوتيون_نيت": "sb3_contrib.common.maskable.distributions.MaskableMultiCategoricalDistribution.proba_distribution_net",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_مولتي_كاتيجوريكال_ديستريبوتيون_سجل_بروب": "sb3_contrib.common.maskable.distributions.MaskableMultiCategoricalDistribution.log_prob",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_مولتي_كاتيجوريكال_ديستريبوتيون_سجل_بروب_فروم_بارامس": "sb3_contrib.common.maskable.distributions.MaskableMultiCategoricalDistribution.log_prob_from_params",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_مولتي_كاتيجوريكال_ديستريبوتيون_عينة": "sb3_contrib.common.maskable.distributions.MaskableMultiCategoricalDistribution.sample",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_مولتي_كاتيجوريكال_ديستريبوتيون_نمط": "sb3_contrib.common.maskable.distributions.MaskableMultiCategoricalDistribution.mode",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماسكابل_مولتي_كاتيجوريكال_ديستريبوتيون_ينتروبي": "sb3_contrib.common.maskable.distributions.MaskableMultiCategoricalDistribution.entropy",
    "سب_3_كونتريب_كومون_ماسكابل_ديستريبوتيونس_ماك_ماسكيد_بروبا_ديستريبوتيون": "sb3_contrib.common.maskable.distributions.make_masked_proba_distribution",
    "سب_3_كونتريب_كومون_ماسكابل_كالباكس_ماسكابل_يفال_رد_نداء": "sb3_contrib.common.maskable.callbacks.MaskableEvalCallback",
    "سب_3_كونتريب_كومون_ماسكابل_وتيلس_جلب_اكتيون_ماسكس": "sb3_contrib.common.maskable.utils.get_action_masks",
    "سب_3_كونتريب_كومون_ماسكابل_وتيلس_هل_ماسكينج_سوبورتيد": "sb3_contrib.common.maskable.utils.is_masking_supported",
    "سب_3_كونتريب_كومون_ماسكابل_يفالواتيون_يفالوات_بوليسي": "sb3_contrib.common.maskable.evaluation.evaluate_policy",
    "سب_3_كونتريب_كومون_وتيلس_فلات_جراد": "sb3_contrib.common.utils.flat_grad",
    "سب_3_كونتريب_كومون_وتيلس_كوانتيل_هوبير_لوس": "sb3_contrib.common.utils.quantile_huber_loss",
    "سب_3_كونتريب_كومون_وتيلس_كونجوجات_جرادينت_سولفير": "sb3_contrib.common.utils.conjugate_gradient_solver",
    "سب_3_كونتريب_كومون_ورابيرس_اكتيون_ماسكير_اكتيون_ماسكير": "sb3_contrib.common.wrappers.action_masker.ActionMasker",
    "سب_3_كونتريب_كومون_ورابيرس_اكتيون_ماسكير_اكتيون_ماسكير_اكتيون_ماسكس": "sb3_contrib.common.wrappers.action_masker.ActionMasker.action_masks",
    "سب_3_كونتريب_كومون_ورابيرس_وقت_فيتور_وقت_فيتور_غلاف": "sb3_contrib.common.wrappers.time_feature.TimeFeatureWrapper",
    "سب_3_كونتريب_كومون_ورابيرس_وقت_فيتور_وقت_فيتور_غلاف_ريسيت": "sb3_contrib.common.wrappers.time_feature.TimeFeatureWrapper.reset",
    "سب_3_كونتريب_كومون_ورابيرس_وقت_فيتور_وقت_فيتور_غلاف_ستيب": "sb3_contrib.common.wrappers.time_feature.TimeFeatureWrapper.step",
    "سب_3_كونتريب_كومون_ينفس_ينفاليد_اكتيونس_ينف_ينفاليد_اكتيون_ينف_ديسكريت": "sb3_contrib.common.envs.invalid_actions_env.InvalidActionEnvDiscrete",
    "سب_3_كونتريب_كومون_ينفس_ينفاليد_اكتيونس_ينف_ينفاليد_اكتيون_ينف_ديسكريت_اكتيون_ماسكس": "sb3_contrib.common.envs.invalid_actions_env.InvalidActionEnvDiscrete.action_masks",
    "سب_3_كونتريب_كومون_ينفس_ينفاليد_اكتيونس_ينف_ينفاليد_اكتيون_ينف_مولتي_بيناري": "sb3_contrib.common.envs.invalid_actions_env.InvalidActionEnvMultiBinary",
    "سب_3_كونتريب_كومون_ينفس_ينفاليد_اكتيونس_ينف_ينفاليد_اكتيون_ينف_مولتي_بيناري_اكتيون_ماسكس": "sb3_contrib.common.envs.invalid_actions_env.InvalidActionEnvMultiBinary.action_masks",
    "سب_3_كونتريب_كومون_ينفس_ينفاليد_اكتيونس_ينف_ينفاليد_اكتيون_ينف_مولتي_ديسكريت": "sb3_contrib.common.envs.invalid_actions_env.InvalidActionEnvMultiDiscrete",
    "سب_3_كونتريب_كومون_ينفس_ينفاليد_اكتيونس_ينف_ينفاليد_اكتيون_ينف_مولتي_ديسكريت_اكتيون_ماسكس": "sb3_contrib.common.envs.invalid_actions_env.InvalidActionEnvMultiDiscrete.action_masks",
}

SB3_CONTRIB_CONSTS = {
    "سب_3_كونتريب_تقك_بوليسيس_LOG_STD_MAX": "sb3_contrib.tqc.policies.LOG_STD_MAX",
    "سب_3_كونتريب_تقك_بوليسيس_LOG_STD_MIN": "sb3_contrib.tqc.policies.LOG_STD_MIN",
    "سب_3_كونتريب_كروسق_بوليسيس_LOG_STD_MAX": "sb3_contrib.crossq.policies.LOG_STD_MAX",
    "سب_3_كونتريب_كروسق_بوليسيس_LOG_STD_MIN": "sb3_contrib.crossq.policies.LOG_STD_MIN",
    "سب_3_كونتريب_كومون_ماسكابل_وتيلس_يكسبيكتيد_ميثود_NAME": "sb3_contrib.common.maskable.utils.EXPECTED_METHOD_NAME",
}

IMPORT_MODULES = ['sb3_contrib', 'sb3_contrib.ars.ars', 'sb3_contrib.ars.policies', 'sb3_contrib.common.envs.invalid_actions_env', 'sb3_contrib.common.maskable.buffers', 'sb3_contrib.common.maskable.callbacks', 'sb3_contrib.common.maskable.distributions', 'sb3_contrib.common.maskable.evaluation', 'sb3_contrib.common.maskable.policies', 'sb3_contrib.common.maskable.utils', 'sb3_contrib.common.recurrent.buffers', 'sb3_contrib.common.recurrent.policies', 'sb3_contrib.common.recurrent.type_aliases', 'sb3_contrib.common.torch_layers', 'sb3_contrib.common.utils', 'sb3_contrib.common.vec_env.async_eval', 'sb3_contrib.common.wrappers.action_masker', 'sb3_contrib.common.wrappers.time_feature', 'sb3_contrib.crossq.crossq', 'sb3_contrib.crossq.policies', 'sb3_contrib.ppo_mask.ppo_mask', 'sb3_contrib.ppo_recurrent.ppo_recurrent', 'sb3_contrib.qrdqn.policies', 'sb3_contrib.qrdqn.qrdqn', 'sb3_contrib.tqc.policies', 'sb3_contrib.tqc.tqc', 'sb3_contrib.trpo.trpo']
IMPORT_CHECK = r"(?<![\w.])(?:sb3_contrib)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

SB3_CONTRIB_HELP = [
    "# sb3_contrib - مكتبة sb3_contrib للغة APL",
]

_SB3_CONTRIB_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _sb3_contrib_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in SB3_CONTRIB_CONSTS:
        return SB3_CONTRIB_CONSTS[word]
    if word in SB3_CONTRIB_FUNCS:
        return SB3_CONTRIB_FUNCS[word] + (open_paren or "")
    return match.group(0)


def SB3_CONTRIB_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _SB3_CONTRIB_TOKEN.sub(_sb3_contrib_replace, text)
