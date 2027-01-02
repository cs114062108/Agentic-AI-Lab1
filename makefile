# For customized scp

course:
	scp agent:~/Lab_114062108/data/raw_course_snapshot.json data/

tool_preview:
	scp agent:~/Lab_114062108/results/tool_schemas.json results/
	scp agent:~/Lab_114062108/results/tool_instructions.md results/

q2_code:
	scp lab1_q2_experiments.py agent:~/Lab_114062108/

q2_result:
	scp agent:~/Lab_114062108/results/q2_experiments.json results/Lab1/

q3_code:
	scp lab1_q3_agent.py agent:~/Lab_114062108/

q3_result:
	scp agent:~/Lab_114062108/results/q3_history.json results/Lab1/
	scp agent:~/Lab_114062108/results/q3_feasible_messages.json results/Lab1/
	scp agent:~/Lab_114062108/results/q3_infeasible_messages.json results/Lab1/

model_code:
	scp lab1_model_compare.py agent:~/Lab_114062108/

model_result:
	scp agent:~/Lab_114062108/results/q2_model_comparison.json results/Lab1/

agent:
	scp src/agent/agent_service.py agent:~/Lab_114062108/src/chats/

session:
	scp src/chats/chat_session.py agent:~/Lab_114062108/src/chats/

lab2_q2_code:
	scp src/chats/chat_session.py agent:~/Lab_114062108/src/chats/
	scp run_q2_team.py agent:~/Lab_114062108/

lab2_q2_result:
	scp agent:~/Lab_114062108/results/q2_results.json results/Lab2/
	scp agent:~/Lab_114062108/results/q2_spec_a.json results/Lab2/
	scp agent:~/Lab_114062108/results/q2_spec_b.json results/Lab2/
	scp agent:~/Lab_114062108/results/q2_manager.json results/Lab2/

lab2_q4_result:
	scp agent:~/Lab_114062108/results/q4_results.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_mixed_spec_a.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_mixed_spec_b.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_mixed_manager.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_uniform_spec_a.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_uniform_spec_b.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_uniform_manager.json results/Lab2/

