# Nota tecnica: riesgo del action space en World 1-2

Solo preparada; no se hizo ningun cambio de implementacion.

## Por que SIMPLE_MOVEMENT podria ayudar

Las corridas actuales usan `RIGHT_ONLY`, lo que conserva compatibilidad directa con checkpoints de World 1-1. Ese es el default conservador correcto para v19. El riesgo es que World 1-2 tiene restricciones de timing y posicionamiento mas finas que 1-1: pasillos subterraneos estrechos, tuberias, Piranha Plants, gaps y lifts/plataformas. Una politica que solo puede elegir no-op, right y variantes right-jump/right-run puede tener problemas en secciones donde conviene esperar, saltar sin avanzar o corregir levemente hacia atras.

`SIMPLE_MOVEMENT` normalmente agrega acciones como salto independiente y movimiento hacia la izquierda. Esas acciones podrian ayudar a una variante futura a alinearse sobre plataformas, pausar antes de peligros, recuperarse de un sobreavance o temporizar un salto sin movimiento obligatorio hacia la derecha. Esto no seria una regla manual; seria un action space discreto mas grande para el mismo esquema de aprendizaje DQN.

## Por que rompe compatibilidad directa con checkpoints

La red entrenada con `RIGHT_ONLY` fue construida con el numero de acciones de `RIGHT_ONLY`. Cambiar a `SIMPLE_MOVEMENT` cambia el numero de acciones discretas, por lo que la capa final de Q-values tiene otra dimension de salida. Un `load_state_dict` directo sobre la red completa fallaria porque los pesos y sesgos de la ultima capa no calzan.

Aunque las capas convolucionales y capas densas ocultas puedan representar features visuales utiles, la cabeza final de valores Q es especifica del action space. Un checkpoint `RIGHT_ONLY` no se puede tratar como una politica `SIMPLE_MOVEMENT` completamente compatible.

## Variante futura v20_1_2_simple_movement

Una futura `v20_1_2_simple_movement` podria implementarse de una de estas dos formas documentables:

1. Entrenar desde cero con `SIMPLE_MOVEMENT`, manteniendo DQN vanilla, replay uniforme, target network, Huber loss, exploracion epsilon-greedy y sin reglas manuales de accion.
2. Cargar pesos parciales desde un checkpoint `RIGHT_ONLY`, copiando capas convolucionales y ocultas compatibles, pero excluyendo y reinicializando la capa final de Q-values. Esto seria transferencia de features visuales, no compatibilidad directa de politica.

Para claridad academica, v20 deberia registrar que el action space cambio, que la cabeza de salida fue reinicializada si se usa carga parcial, y que las comparaciones contra variantes `RIGHT_ONLY` ya no son continuaciones directas de checkpoints.

No se implemento codigo v20 en esta preparacion.
